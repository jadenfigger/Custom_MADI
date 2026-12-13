"""Cross-platform numerical replay (Windows vs Sol Linux) and per-arm forward-solver cost.

Uses the trusted local signed source (study root src/), never the returned copy.
1. Recompute the DOP853 reference on Windows for 9 sentinel truths and compare with Sol truth_cache.
2. Re-evaluate each arm at the stored best_params for every 8th truth (all 33 vectors) and compare with stored pred_train.
3. Time one forward evaluation (with Jacobian) of each arm on this PC, and measure each arm's deterministic
   continuum error over all 128 truths (train+holdout, noiseless reference).
usage: python -I replay_and_cost.py <study_root> <extracted_root> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ORIG, RET, OUT = (Path(p).resolve() for p in sys.argv[1:4])
sys.path.insert(0, str(ORIG / "src"))
from bsolver.design import get_holdout_grid, get_train_grid  # noqa: E402
from bsolver.estimators import PreparedEstimator, make_standard_arm_specs  # noqa: E402
from bsolver.physics_ref import reference_signal_grid  # noqa: E402
from bsolver.util import load_config  # noqa: E402

cfg = load_config(ORIG)
fs = json.loads((ORIG / "gate/fstar_calibration.json").read_text())["selected_fstar"]
specs = make_standard_arm_specs(fs["scheme"], int(fs["ramp_intervals"]), int(fs["n_orientation_nodes"]))
ARMS = ["N", "F2", "F8", "Fstar"]
tr, ho = get_train_grid(cfg), get_holdout_grid(cfg)
est_tr = {a: PreparedEstimator(tr, specs[a]) for a in ARMS}
est_ho = {a: PreparedEstimator(ho, specs[a]) for a in ARMS}
truth = np.load(RET / "raw/sol_prod/truth_secret/truth_table.npz")["truth_params"]
out = {}

sent = [0, 16, 32, 48, 64, 80, 96, 112, 86]
ref_diff = 0.0
for i in sent:
    k = f"T{i:03d}"
    c = np.load(RET / f"raw/sol_prod/truth_cache/{k}_ref.npz")
    s_tr = reference_signal_grid(truth[i], tr, n_u=96, rtol=1e-11, atol=1e-13)
    s_ho = reference_signal_grid(truth[i], ho, n_u=96, rtol=1e-11, atol=1e-13)
    ref_diff = max(ref_diff, float(np.max(np.abs(s_tr - c["train_signal"]))), float(np.max(np.abs(s_ho - c["holdout_signal"]))))
out["reference_windows_vs_sol_max_abs_diff_9_sentinels"] = ref_diff

pred_diff = {a: 0.0 for a in ARMS}
for i in range(0, 128, 8):
    d = np.load(RET / f"raw/sol_prod/shards/shard_T{i:03d}.npz")
    bp, ptr, pho = d["primary__best_params"], d["primary__pred_train"], d["primary__pred_holdout"]
    for j, a in enumerate(ARMS):
        for v in range(33):
            s = est_tr[a].evaluate(bp[j, v], with_jac=False)
            h = est_ho[a].evaluate(bp[j, v], with_jac=False)
            pred_diff[a] = max(pred_diff[a], float(np.max(np.abs(s - ptr[j, v]))), float(np.max(np.abs(h - pho[j, v]))))
out["estimator_replay_windows_vs_sol_max_abs_diff_16_truths_x_33_vectors"] = pred_diff

cost = {}
p0 = np.array([0.5, 2.0, 1.0, 20.0])
for a in ARMS:
    est_tr[a].evaluate(p0, with_jac=True)
    n = 200 if a in ("N", "F2") else 40
    t0 = time.perf_counter()
    for _ in range(n):
        est_tr[a].evaluate(p0, with_jac=True)
    cost[a] = (time.perf_counter() - t0) / n * 1e6
out["us_per_train_eval_with_jac_this_pc"] = cost

err = {a: [] for a in ARMS}
for i in range(128):
    c = np.load(RET / f"raw/sol_prod/truth_cache/T{i:03d}_ref.npz")
    ref = np.concatenate([c["train_signal"], c["holdout_signal"]])
    for a in ARMS:
        s = np.concatenate([est_tr[a].evaluate(truth[i], with_jac=False), est_ho[a].evaluate(truth[i], with_jac=False)])
        err[a].append(float(np.max(np.abs(s - ref))))
out["continuum_max_abs_signal_err_128_truths"] = {a: float(max(v)) for a, v in err.items()}
out["continuum_median_of_per_truth_max_err"] = {a: float(np.median(v)) for a, v in err.items()}
out["continuum_max_err_over_sigma50"] = {a: float(max(v)) / 0.02 for a, v in err.items()}
np.savez_compressed(OUT / "tables" / "_continuum_err_per_truth.npz", **{a: np.array(v) for a, v in err.items()})
(OUT / "replay_and_cost.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
