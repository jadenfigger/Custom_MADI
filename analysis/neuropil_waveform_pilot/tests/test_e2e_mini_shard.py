"""Gate 4: end-to-end mini-shards (2 shards x 4 points x 2,000 walkers, with the explicit-3D pair) -> merger -> QC."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from analysis.neuropil_waveform_pilot.sim import run_shard

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parents[1]
MERGE = PILOT / "sol" / "merge_neuropil_pilot.py"
OUT = PILOT / "outputs" / "stage1_e2e.json"

try:
    from numba import cuda
    DEV = "gpu" if cuda.is_available() else "cpu"
except Exception:  # pragma: no cover
    DEV = "cpu"


def test_two_mini_shards_and_merge(tmp_path):
    shard_dir = tmp_path / "shards"
    t0 = time.time()
    for k in (0, 1):
        rc = run_shard.main(["--shard", str(k), "--out-dir", str(shard_dir), "--points-limit", "4", "--n-ens", "4",
                             "--n-walkers", "500", "--n-rep", "1", "--n-stencil", "1", "--device", DEV])
        assert rc == 0
    t_sim = time.time() - t0
    # resume path: a second invocation must reuse every checkpoint and reproduce the shard bit-for-bit
    before = np.load(shard_dir / "shard_00.npz")["S_mean"].copy()
    t1 = time.time()
    assert run_shard.main(["--shard", "0", "--out-dir", str(shard_dir), "--points-limit", "4", "--n-ens", "4",
                           "--n-walkers", "500", "--n-rep", "1", "--n-stencil", "1", "--device", DEV]) == 0
    t_resume = time.time() - t1
    assert np.array_equal(before, np.load(shard_dir / "shard_00.npz")["S_mean"])

    out_dir = tmp_path / "merged"
    res = subprocess.run([sys.executable, str(MERGE), "--shard-dir", str(shard_dir), "--out-dir", str(out_dir),
                          "--n-shards", "2", "--expect-points", "1088", "--allow-incomplete"],
                         capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stdout + res.stderr
    qc = json.loads((out_dir / "neuropil_pilot_sol_qc.json").read_text())
    assert qc["sha_checks"]["all_passed"] is True
    assert qc["nonfinite_counts"] == {"nan_total": 0, "inf_total": 0}
    with np.load(out_dir / "neuropil_pilot_merged.npz", allow_pickle=False) as m:
        C = m["column_labels"].shape[0]
        assert m["point_id"].tolist() == [0, 1, 16, 17, 32, 33, 48, 49]
        assert m["S_mean"].shape == (8, C) and m["S_se"].dtype == np.float32
        assert m["occ_mean"].shape == (8, 3, 35)
        assert m["x3d_S_mean"].shape == (2, C) and m["twin_S_mean"].shape == (2, C)
        assert m["S_ens"].shape == (8, 4, C)
        assert m["dSdk_mean"].shape == (8, C)
        assert m["rep_S_ens"].shape[1:] == (4, C)
        assert m["sten_S_plus_ens"].shape[1:] == (4, C)
        assert np.all(np.abs(m["S_mean"][:, 0] - 1.0) < 1e-12)  # b=0 column
        size = (out_dir / "neuropil_pilot_merged.npz").stat().st_size
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(device=DEV, sim_seconds=t_sim, resume_seconds=t_resume, qc_status=qc["status"],
                                   merged_bytes=size, equilibrium=qc.get("equilibrium", {}) and
                                   {k: v for k, v in qc["equilibrium"].items() if k != "per_point_max_abs_z"}),
                              indent=2, default=float))
