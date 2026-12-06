"""Dry run of EVERY production run spec: 1 batch x 256 walkers each through ccv.simulate.simulate_run.
Checks schema (keys/dtypes/shapes/finite) and zero invariants. NOT production data; nothing is written but a log.

    python tests/production_dryrun.py manifest/manifest_v1.json local_cache/production_dryrun.json [cpu|gpu]
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccv import schema as S, simulate as SM
from ccv.runner import check_arrays

man = json.loads(Path(sys.argv[1]).read_text())
dev = sys.argv[3] if len(sys.argv) > 3 else "gpu"
out, bad = [], 0
for r0 in man["runs"]:
    r = copy.deepcopy(r0); r["n_batches"] = 1; r["walkers_per_batch"] = 256
    t = time.time()
    try:
        arrs, info = SM.simulate_run(r, dev, log=None)
        errs = check_arrays(r["kind"], 1, arrs)
        for name, key in S.ZERO_INVARIANTS[r["kind"]]:
            a = arrs[name] if key is None else arrs[name][:, S.CELL_COUNTERS.index(key)]
            if np.any(a):
                errs.append(f"{name}:{key} nonzero")
        geo = info.get("geometry") or info.get("geometry_A") or {}
        rec = dict(run_id=r["run_id"], ok=not errs, errors=errs, seconds=round(time.time() - t, 2),
                   V_um3=geo.get("V_um3"), V_soma_um3=geo.get("V_soma_um3"), gap_min=geo.get("gap_min"),
                   n_prim=geo.get("n_prim"), topology=geo.get("topology"))
    except Exception as e:
        rec = dict(run_id=r["run_id"], ok=False, errors=[repr(e)], seconds=round(time.time() - t, 2))
    bad += not rec["ok"]
    out.append(rec)
    print(("OK  " if rec["ok"] else "BAD ") + json.dumps(rec), flush=True)
Path(sys.argv[2]).write_text(json.dumps(dict(manifest_sha256=__import__("hashlib").sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
                                            device=dev, n_runs=len(out), n_bad=bad, runs=out), indent=1))
print(f"dry run: {len(out)} runs, {bad} bad")
sys.exit(1 if bad else 0)
