"""Operational tests for ccv.runner, ccv.merge, sol/make_archive.py and the Slurm scripts (Role 3).

The simulator is faked: ``ccv.simulate.simulate_run`` is monkeypatched (a stub module is inserted if
``ccv.simulate`` does not exist yet). Run with ``python -m pytest tests/test_runner_merge.py``.
"""
from __future__ import annotations

import importlib
import io
import json
import shutil
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccv import merge, runner  # noqa: E402
from ccv import schema as S  # noqa: E402

SOL = ROOT / "sol"
sys.path.insert(0, str(SOL))
import make_archive  # noqa: E402

MANIFEST_VERSION = "ccv-v1-production"

# (run_id, task, kind, seed, pair_id)
RUN_SPECS = [
    ("vox_sphere_R5_D3", 0, "voxel", 1000, None),
    ("conv_sphere_R5_ts05", 0, "convergence", 2000, None),
    ("pre_sphere_R5", 1, "preflight", 3000, None),
    ("loc_pair_ext_d6", 1, "locality_pair", 4000, "ext_d6"),
    ("lat_R5", 2, "lattice", 5000, None),
]
N_TASKS = 3
NB = 2


# ----------------------------------------------------------------------------- fixtures / helpers
def make_arrays(kind: str, nb: int, seed: int) -> dict:
    """Random schema-valid arrays with all invariants satisfied."""
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, (dt, shp) in runner.expected_spec(kind, nb).items():
        if dt.kind == "f":
            arrays[name] = rng.uniform(-1.0, 1.0, size=shp).astype(dt)
        else:
            arrays[name] = rng.integers(0, 50, size=shp).astype(dt)
    arrays["batch_seed"] = np.array([S.batch_seed(seed, b) for b in range(nb)], dtype=np.int64)
    arrays["n_walkers"] = np.full(nb, 64, dtype=np.int64)
    # lead amendment A9: physically consistent bookkeeping (64 walkers x 57000 steps, ts = 1 us)
    steps = S.n_steps(1.0)
    for cname in ("counters", "counters_A", "counters_B"):
        if cname in arrays:
            arrays[cname][:, S.CELL_COUNTERS.index("proposals")] = 64 * steps
    if "lattice_tallies" in arrays:
        t = {k: i for i, k in enumerate(S.LATTICE_TALLIES)}
        arrays["lattice_tallies"][:, t["proposals"]] = 64 * steps
        arrays["lattice_tallies"][:, t["steps_inside"]] = 30 * steps
        arrays["lattice_tallies"][:, t["steps_outside"]] = 34 * steps
        arrays["lattice_tallies"][:, t["n_start_inside"]] = 30
    for cname in ("counters", "counters_A", "counters_B"):
        if cname in arrays:
            for key in ("cell_violations", "outside_violations"):
                arrays[cname][:, S.CELL_COUNTERS.index(key)] = 0
    if kind == "locality_pair":
        enc = rng.integers(5, 20, size=(nb, S.U.N_PAIRS)).astype(np.int64)
        arrays["enc_count"] = enc
        arrays["diverged"] = (rng.random((nb, S.U.N_PAIRS)) * (enc + 1)).astype(np.int64)
        arrays["identity_violations"] = np.zeros(nb, dtype=np.int64)
    return arrays


@pytest.fixture
def fake(monkeypatch):
    """Monkeypatch ccv.simulate.simulate_run. ``ctl['mutate'](arrays, run)`` may corrupt output."""
    try:
        mod = importlib.import_module("ccv.simulate")
    except ImportError:
        mod = types.ModuleType("ccv.simulate")
        monkeypatch.setitem(sys.modules, "ccv.simulate", mod)
    ctl = {"calls": [], "mutate": None}

    def simulate_run(run, device, scale=1.0, log=print):
        ctl["calls"].append(run["run_id"])
        arrays = make_arrays(run["kind"], int(run["n_batches"]), int(run["seed"]))
        if ctl["mutate"] is not None:
            ctl["mutate"](arrays, run)
        info = {"walker_steps": 1000 * int(run["n_batches"]), "gpu_name": "fake-gpu",
                "geometry": {"builder": run["morphology"]["builder"]}}
        return arrays, info

    monkeypatch.setattr(mod, "simulate_run", simulate_run, raising=False)
    return ctl


def make_run(run_id, task, kind, seed, pair_id):
    return {"run_id": run_id, "task": task, "kind": kind,
            "morphology": {"builder": "sphere", "kwargs": {"R": 5.0}},
            "D": 3.0, "ts_us": 1.0, "n_batches": NB, "walkers_per_batch": 64,
            "seed": seed, "pair_id": pair_id, "est_walker_steps": 6.0e4}


def write_manifest(path: Path, runs=None, note="v1") -> Path:
    if runs is None:
        runs = [make_run(*spec) for spec in RUN_SPECS]
    m = {"manifest_version": MANIFEST_VERSION, "schema_version": 1, "phase": "production",
         "n_tasks": N_TASKS, "global": {"note": note}, "runs": runs}
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def study(tmp_path):
    m = write_manifest(tmp_path / "manifest.json")
    manifest, msha = runner.load_manifest(m)
    return {"dir": tmp_path, "manifest": m, "msha": msha,
            "runs": {r["run_id"]: r for r in manifest["runs"]}, "out": tmp_path / "shards"}


def run_args(study, task, *extra):
    return ["--manifest", str(study["manifest"]), "--task", str(task),
            "--out-dir", str(study["out"]), "--device", "cpu", *extra]


def run_all(study, *extra):
    codes = [runner.main(run_args(study, t, *extra)) for t in range(N_TASKS)]
    return codes


def merge_args(study, *extra, merged="merged.npz", qc="qc.json"):
    return ["--manifest", str(study["manifest"]), "--shard-dir", str(study["out"]),
            "--out", str(study["dir"] / merged), "--qc", str(study["dir"] / qc), *extra]


def read_qc(study, qc="qc.json"):
    return json.loads((study["dir"] / qc).read_text(encoding="utf-8"))


def load_arrays(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "meta_json"}


def write_shard(out_dir: Path, run: dict, arrays: dict, manifest_sha: str, *, scale=1.0,
                meta_run=None, name=None, side_overrides=None) -> Path:
    """Write a shard with a *valid* sidecar and arbitrary arrays (used to build bad shards)."""
    rid = run["run_id"]
    name = name or rid
    code = runner.code_sha256()
    meta = {"run": run if meta_run is None else meta_run, "info": {"walker_steps": 1},
            "manifest_sha256": manifest_sha, "code_sha256": code,
            "schema_version": S.SCHEMA_VERSION, "scale": float(scale)}
    payload = dict(arrays)
    payload["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    npz = out_dir / f"{name}.npz"
    with open(npz, "wb") as f:
        np.savez(f, **payload)
    side = {"run_id": rid, "kind": run["kind"], "manifest_sha256": manifest_sha,
            "manifest_version": MANIFEST_VERSION, "code_sha256": code,
            "schema_version": S.SCHEMA_VERSION, "scale": float(scale),
            "npz_sha256": runner.sha256_file(npz), "npz_bytes": npz.stat().st_size,
            "elapsed_s": 1.0, "walker_steps": 1, "host": "test", "device": "cpu"}
    if side_overrides:
        side.update(side_overrides)
    (out_dir / f"{name}.json").write_text(json.dumps(side), encoding="utf-8")
    return npz


def rewrite(study, rid, mutate=None):
    """Rewrite one good shard with mutated arrays and a valid sidecar."""
    arrays = load_arrays(study["out"] / f"{rid}.npz")
    if mutate is not None:
        mutate(arrays)
    return write_shard(study["out"], study["runs"][rid], arrays, study["msha"])


def cell_idx(key):
    return S.CELL_COUNTERS.index(key)


@pytest.fixture
def good(study, fake):
    """A complete, valid production-like shard set (all five kinds, three tasks)."""
    assert run_all(study) == [0, 0, 0]
    assert merge.main(merge_args(study)) == 0
    return study


# ----------------------------------------------------------------------------- runner
def test_list_prints_task_runs(study, capsys):
    assert runner.main(["--manifest", str(study["manifest"]), "--task", "0", "--list"]) == 0
    out = capsys.readouterr().out
    assert "vox_sphere_R5_D3" in out and "conv_sphere_R5_ts05" in out and "lat_R5" not in out


def test_end_to_end_run_then_merge_passes(study, fake):
    assert run_all(study) == [0, 0, 0]
    assert sorted(fake["calls"]) == sorted(s[0] for s in RUN_SPECS)
    for spec in RUN_SPECS:
        rid = spec[0]
        assert (study["out"] / f"{rid}.npz").is_file()
        side = json.loads((study["out"] / f"{rid}.json").read_text(encoding="utf-8"))
        assert side["manifest_sha256"] == study["msha"]
        assert side["run_id"] == rid and side["scale"] == 1.0
        assert side["npz_sha256"] == runner.sha256_file(study["out"] / f"{rid}.npz")
    assert merge.main(merge_args(study)) == 0
    qc = read_qc(study)
    assert qc["complete"] is True and qc["n_merged"] == len(RUN_SPECS) and not qc["errors"]
    assert qc["merged_sha256"] == runner.sha256_file(study["dir"] / "merged.npz")
    with np.load(study["dir"] / "merged.npz", allow_pickle=False) as z:
        assert "vox_sphere_R5_D3__S_powder" in z.files
        assert "manifest_json" in z.files and "qc_json" in z.files


def test_restart_skips_valid_shards(study, fake):
    assert run_all(study) == [0, 0, 0]
    n_first = len(fake["calls"])
    assert run_all(study) == [0, 0, 0]
    assert len(fake["calls"]) == n_first  # nothing re-simulated


def test_stale_tmp_files_removed(study, fake):
    study["out"].mkdir(parents=True)
    stale = [study["out"] / "vox_sphere_R5_D3.npz.tmp.4242",
             study["out"] / "vox_sphere_R5_D3.json.tmp.4242"]
    for p in stale:
        p.write_bytes(b"garbage")
    assert runner.main(run_args(study, 0)) == 0
    assert not any(p.exists() for p in stale)


def test_max_minutes_zero_exits_2_and_resumes(study, fake):
    assert runner.main(run_args(study, 0, "--max-minutes", "0")) == 2
    assert fake["calls"] == []
    assert runner.main(run_args(study, 0)) == 0  # resubmission resumes
    assert sorted(fake["calls"]) == ["conv_sphere_R5_ts05", "vox_sphere_R5_D3"]


def test_runner_refuses_nan_output(study, fake):
    def nan_mutate(arrays, run):
        arrays["S_powder"][0, 0, 0] = np.nan
    fake["mutate"] = nan_mutate
    assert runner.main(run_args(study, 0, "--runs", "vox_sphere_R5_D3")) == 1
    assert not (study["out"] / "vox_sphere_R5_D3.npz").exists()
    assert not (study["out"] / "vox_sphere_R5_D3.json").exists()


def test_runner_refuses_wrong_shape_output(study, fake):
    def bad_shape(arrays, run):
        arrays["M2"] = arrays["M2"][:1]
    fake["mutate"] = bad_shape
    assert runner.main(run_args(study, 0, "--runs", "vox_sphere_R5_D3")) == 1
    assert not (study["out"] / "vox_sphere_R5_D3.npz").exists()


def test_runner_unknown_run_id_is_an_error(study, fake):
    assert runner.main(run_args(study, 0, "--runs", "no_such_run")) == 1


def test_scale_mismatch_is_not_skipped(study, fake):
    assert runner.main(run_args(study, 2, "--runs", "lat_R5")) == 0  # scale 1.0 shard
    n = len(fake["calls"])
    assert runner.main(run_args(study, 2, "--runs", "lat_R5", "--scale", "0.5")) == 0
    assert len(fake["calls"]) == n + 1  # reduced-scale run is not a valid shard for scale 1.0


# ----------------------------------------------------------------------------- merge: passing cases
def test_allow_incomplete_with_missing_shard(good):
    study = good
    (study["out"] / "lat_R5.npz").unlink()
    (study["out"] / "lat_R5.json").unlink()
    assert merge.main(merge_args(study)) == 1
    assert merge.main(merge_args(study, "--allow-incomplete")) == 0
    qc = read_qc(study)
    assert qc["complete"] is False and qc["missing_runs"] == ["lat_R5"]


def test_reduced_scale_only_with_allow_incomplete(study, fake):
    assert runner.main(run_args(study, 2, "--scale", "0.1")) == 0  # lat_R5 at scale 0.1 only
    assert merge.main(merge_args(study)) == 1  # strict: scale != 1 and missing runs
    assert merge.main(merge_args(study, "--allow-incomplete")) == 0
    qc = read_qc(study)
    assert qc["complete"] is False and qc["runs"]["lat_R5"]["scale"] == 0.1
    assert len(qc["missing_runs"]) == len(RUN_SPECS) - 1


# ----------------------------------------------------------------------------- merge: failure cases
def test_corrupted_npz_bytes_fail_sha(good):
    study = good
    p = study["out"] / "conv_sphere_R5_ts05.npz"
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    p.write_bytes(bytes(raw))
    assert merge.main(merge_args(study)) == 1
    assert any("sha256" in e for e in read_qc(study)["errors"])


def test_missing_shard_fails(good):
    study = good
    (study["out"] / "pre_sphere_R5.json").unlink()
    (study["out"] / "pre_sphere_R5.npz").unlink()
    assert merge.main(merge_args(study)) == 1


def test_partial_shard_fails(good):
    study = good
    (study["out"] / "pre_sphere_R5.json").unlink()
    assert merge.main(merge_args(study, "--allow-incomplete")) == 1


def test_duplicate_run_claim_fails(good):
    study = good
    shutil.copy(study["out"] / "vox_sphere_R5_D3.npz", study["out"] / "vox_copy.npz")
    shutil.copy(study["out"] / "vox_sphere_R5_D3.json", study["out"] / "vox_copy.json")
    assert merge.main(merge_args(study)) == 1
    errs = " ".join(read_qc(study)["errors"])
    assert "duplicate claim" in errs and "vox_copy" in errs


def test_extra_unknown_shard_fails(good, study):
    stranger = dict(study["runs"]["lat_R5"], run_id="stranger")
    write_shard(study["out"], stranger, load_arrays(study["out"] / "lat_R5.npz"), study["msha"])
    assert merge.main(merge_args(study)) == 1
    assert "stranger" in read_qc(study)["unknown_files"]


def test_hand_written_nan_shard_fails(good, study):
    arrays = load_arrays(study["out"] / "vox_sphere_R5_D3.npz")
    arrays["S_powder"][1, 2, 3] = np.nan
    write_shard(study["out"], study["runs"]["vox_sphere_R5_D3"], arrays, study["msha"])
    assert merge.main(merge_args(study)) == 1
    assert any("non-finite" in e for e in read_qc(study)["errors"])


def test_wrong_shape_fails(good, study):
    def mutate(a):
        a["S_powder"] = a["S_powder"][:1]
    rewrite(study, "vox_sphere_R5_D3", mutate)
    assert merge.main(merge_args(study)) == 1


def test_nonzero_cell_violations_fail(good, study):
    def mutate(a):
        a["counters"][0, cell_idx("cell_violations")] = 1
    rewrite(study, "vox_sphere_R5_D3", mutate)
    assert merge.main(merge_args(study)) == 1
    assert any("cell_violations" in e for e in read_qc(study)["errors"])


def test_nonzero_identity_violations_fail(good, study):
    def mutate(a):
        a["identity_violations"][1] = 1
    rewrite(study, "loc_pair_ext_d6", mutate)
    assert merge.main(merge_args(study)) == 1
    assert any("identity_violations" in e for e in read_qc(study)["errors"])


def test_diverged_greater_than_enc_count_fails(good, study):
    def mutate(a):
        a["diverged"][0, 0] = a["enc_count"][0, 0] + 1
    rewrite(study, "loc_pair_ext_d6", mutate)
    assert merge.main(merge_args(study)) == 1
    assert any("diverged > enc_count" in e for e in read_qc(study)["errors"])


def test_manifest_edited_after_run_fails(good, study):
    m = json.loads(study["manifest"].read_text(encoding="utf-8"))
    m["global"]["note"] = "edited after the runs"
    study["manifest"].write_text(json.dumps(m, indent=2), encoding="utf-8")
    assert merge.main(merge_args(study)) == 1
    assert any("manifest_sha256" in e for e in read_qc(study)["errors"])


def test_repeated_batch_seed_fails(good, study):
    donor = load_arrays(study["out"] / "conv_sphere_R5_ts05.npz")

    def mutate(a):
        a["batch_seed"] = donor["batch_seed"].copy()
    rewrite(study, "vox_sphere_R5_D3", mutate)
    assert merge.main(merge_args(study)) == 1
    assert any("batch_seed" in e for e in read_qc(study)["errors"])


# ----------------------------------------------------------------------------- archive and Slurm
def _make_fake_root(root: Path) -> None:
    (root / "ccv").mkdir(parents=True)
    (root / "manifest").mkdir()
    (root / "sol").mkdir()
    (root / "ccv" / "__init__.py").write_bytes(b"")
    (root / "ccv" / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (root / "manifest" / "manifest_v1.json").write_bytes(
        b'{\r\n "manifest_version": "ccv-v1-production"\r\n}\r\n')
    (root / "sol" / "x.sbatch").write_bytes(b"#!/bin/bash\r\n#SBATCH --export=NONE\r\necho hi\r\n")
    (root / "sol" / "make_archive.py").write_bytes(b"# not a member\n")
    (root / "README.md").write_bytes(b"readme\r\n")
    # things that must never be shipped
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_bytes(b"# test\n")
    (root / "local_cache").mkdir()
    (root / "local_cache" / "junk.bin").write_bytes(b"junk")
    (root / "data").mkdir()
    (root / "data" / "shard.npz").write_bytes(b"data")
    (root / "ccv" / "notes.txt").write_bytes(b"notes")


def test_archive_members_exact_lf_only_and_deterministic(tmp_path):
    root = tmp_path / "root"
    _make_fake_root(root)
    archive, sha, members = make_archive.build_archive(root, tmp_path / "out", "t1")
    expected = ["SHA256SUMS", "README.md", "ccv/__init__.py", "ccv/a.py",
                "manifest/manifest_v1.json", "sol/x.sbatch"]
    assert sorted(members) == sorted(expected)
    with tarfile.open(archive, "r:gz") as tf:
        names = sorted(tf.getnames())
        assert names == sorted(expected)
        for m in tf.getmembers():
            data = tf.extractfile(m).read()
            assert b"\r" not in data, m.name
            assert m.mtime == 0 and m.uid == 0 and m.gid == 0
            want = 0o755 if m.name.endswith(".sbatch") else 0o644
            assert m.mode == want, m.name
        sums = tf.extractfile("SHA256SUMS").read().decode("ascii")
        for line in sums.splitlines():
            digest, name = line.split("  ", 1)
            assert digest == runner.sha256_bytes(tf.extractfile(name).read().replace(b"\r", b""))
    side = (tmp_path / "out" / "ccv_transfer_t1.tar.gz.sha256").read_text()
    assert side == f"{sha}  ccv_transfer_t1.tar.gz\n"
    _, sha2, _ = make_archive.build_archive(root, tmp_path / "out2", "t1")
    assert sha2 == sha  # byte-identical rebuild


def test_real_sbatch_scripts_are_slurm_safe():
    scripts = sorted(SOL.glob("*.sbatch"))
    assert {p.name for p in scripts} >= {"ccv_array.sbatch", "ccv_merge.sbatch"}
    for p in scripts:
        raw = p.read_bytes()
        assert raw.startswith(b"#!/bin/bash\n"), p.name
        assert b"\r" not in raw, p.name
        assert b"--export=NONE" in raw, p.name
        assert b"set -u" not in raw, p.name
        assert b"sleep " not in raw, p.name
        assert b"conda activate" not in raw, p.name
    arr = (SOL / "ccv_array.sbatch").read_bytes()
    assert b'python -m ccv.runner' in arr and b"--max-minutes" in arr
    assert b"CCV_ENV=" in arr
