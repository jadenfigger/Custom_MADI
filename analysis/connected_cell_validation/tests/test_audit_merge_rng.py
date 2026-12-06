"""Role 4 audit: merger strictness probes and RNG/stream checks (CPU, cheap)."""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ccv import engine, merge, runner, schema, simulate  # noqa: E402


def test_batch_seed_identifiers_unique_over_production_manifest():
    m = json.load(open(os.path.join(ROOT, "manifest", "manifest_v1.json")))
    ids = [simulate.batch_seed(r["seed"], b) for r in m["runs"] for b in range(r["n_batches"])]
    assert len(set(ids)) == len(ids) == sum(r["n_batches"] for r in m["runs"])


def test_engine_increments_moments_and_independence():
    """Free-walk increments (first 64 steps, debug record): mean 0, sd sigma, no x/y/z or lag correlation,
    spare-alternation (period 2) free of structure, no correlation between neighbouring walkers."""
    n, nrec = 20000, 64
    D, ts = 3.0, 1e-3
    sigma = math.sqrt(2 * D * ts)
    res = engine.run_batch(None, None, None, None, None, None, np.zeros((n, 3)), np.zeros(n, np.int64), D, ts,
                           1234567, 3, "cpu", mode="free", debug_incr=nrec)
    inc = res.incr / sigma                                   # (n, 64, 3)
    N = inc.size
    se = 1 / math.sqrt(N)
    assert abs(inc.mean()) < 5 * se
    assert abs(inc.std() - 1) < 5 / math.sqrt(2 * N)
    kurt = (inc ** 4).mean()
    assert abs(kurt - 3) < 6 * math.sqrt(24 / N)
    n_pairs = inc.shape[0] * inc.shape[1]
    se_c = 1 / math.sqrt(n_pairs)
    for a, b in ((0, 1), (0, 2), (1, 2)):                    # components of the same step
        assert abs(np.mean(inc[..., a] * inc[..., b])) < 5 * se_c
    for lag in (1, 2, 3):                                    # across steps (alternating 4/2 draws)
        for c in range(3):
            assert abs(np.mean(inc[:, lag:, c] * inc[:, :-lag, c])) < 5 * se_c
    assert abs(np.mean(inc[1:, :, 0] * inc[:-1, :, 0])) < 5 * se_c   # neighbouring walkers


def test_free_walk_M2_and_trapezoid():
    D, ts, n = 3.0, 1e-2, 20000
    res = engine.run_batch(None, None, None, None, None, None, np.zeros((n, 3)), np.zeros(n, np.int64), D, ts, 7, 0,
                           "cpu", mode="free")
    snaps = sorted({float(t) for d, Dl in [(8, 19), (8, 49), (6, 13), (6, 30), (8, 13), (8, 30), (6, 19), (6, 49)]
                    for t in (d, Dl, Dl + d)})
    for d, Dl in [(8, 19), (6, 30), (8, 49)]:
        i, j, k = snaps.index(float(d)), snaps.index(float(Dl)), snaps.index(float(Dl + d))
        dm = res.Y[:, i] + res.Y[:, j] - res.Y[:, k]
        per = (dm ** 2).sum(1) / 3.0
        ref = 2 * D * d ** 2 * (Dl - d / 3.0)
        se = per.std(ddof=1) / math.sqrt(n)
        assert abs(per.mean() - ref) < 4 * se, (d, Dl, per.mean(), ref, se)


def _zero_shard(tmp_path, run):
    nb = run["n_batches"]
    arrays = {}
    for name, (dt, shape) in schema.SCHEMA[run["kind"]].items():
        arrays[name] = np.zeros(tuple(nb if s == "nb" else s for s in shape), dtype=dt)
    arrays["batch_seed"] = np.arange(1, nb + 1, dtype=np.int64) + 10 ** 12
    arrays["n_walkers"] = np.full(nb, run["walkers_per_batch"], np.int64)
    mpath = os.path.join(ROOT, "manifest", "manifest_preflight.json")
    msha = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
    meta = {"run": run, "info": {}, "manifest_sha256": msha, "code_sha256": "x" * 64, "schema_version": 1,
            "scale": 1.0}
    npz = tmp_path / f"{run['run_id']}.npz"
    np.savez(npz, meta_json=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    side = {"run_id": run["run_id"], "kind": run["kind"], "manifest_sha256": msha,
            "manifest_version": "ccv-v1-preflight", "code_sha256": "x" * 64, "schema_version": 1, "scale": 1.0,
            "npz_sha256": runner.sha256_file(npz), "npz_bytes": npz.stat().st_size}
    (tmp_path / f"{run['run_id']}.json").write_text(json.dumps(side))
    return mpath


@pytest.mark.xfail(reason="merger accepts a physically empty shard (zero proposals, zero signal, wrong n_walkers "
                          "never cross-checked); flips to XPASS when the merger validates counters/n_walkers",
                   strict=False)
def test_merger_rejects_empty_shard(tmp_path):
    man = json.load(open(os.path.join(ROOT, "manifest", "manifest_preflight.json")))
    run = [r for r in man["runs"] if r["run_id"] == "pre_sph_R5_D3"][0]
    mpath = _zero_shard(tmp_path, run)
    rc = merge.main(["--manifest", mpath, "--shard-dir", str(tmp_path), "--out", str(tmp_path / "m.npz"),
                     "--allow-incomplete"])
    assert rc != 0


def test_simulate_run_rerun_arrays_bitwise_identical_cpu():
    """Rerun with identical seeds gives identical arrays (restart/bitwise-reproducibility claim, CPU)."""
    man = json.load(open(os.path.join(ROOT, "manifest", "manifest_preflight.json")))
    run = [r for r in man["runs"] if r["run_id"] == "pre_rad_thick_l40_D3"][0]
    run = dict(run, n_batches=2, walkers_per_batch=64)
    a1, _ = simulate.simulate_run(dict(run), "cpu", log=None)
    a2, _ = simulate.simulate_run(dict(run), "cpu", log=None)
    for k in a1:
        assert np.array_equal(a1[k], a2[k]), k
    # different batches use different streams
    assert not np.array_equal(a1["S_powder"][0], a1["S_powder"][1])
