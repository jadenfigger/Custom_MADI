"""Pass/fail checks for a merged PREFLIGHT or PILOT file, runnable on Sol (numpy only). Lead-owned.

    python -m ccv.preflight_check --merged M.npz --qc QC.json --production-manifest manifest/manifest_v1.json

Checks (each prints PASS/FAIL):
  merge complete for the manifest at the scale used; GPU name present (CUDA ran);
  G1 b = 0 signal exactly 1; zero cell/outside violations; locality identity violations = 0 and diverged <= encounters;
  lattice: k_phys within 4 Poisson SE + 2% of k_true; soma occupancy at t = 0 vs V_soma/V_cell (uniform start);
  throughput -> projected production GPU time per task, and the sizing rule:
     every production RUN must fit in the runner's --max-minutes (100) with a x2 safety factor.
Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from . import schema as S
from . import units as U

UNIT_STEPS = 16 * 65536 * 57000          # walker-steps in 1 cost unit
MAX_MINUTES = 100.0
SAFETY = 2.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--qc", required=True)
    ap.add_argument("--production-manifest", required=True)
    a = ap.parse_args(argv)
    z = np.load(a.merged, allow_pickle=False)
    qc = json.loads(open(a.qc, encoding="utf-8").read())
    man = json.loads(str(z["manifest_json"][()]))
    prod = json.loads(open(a.production_manifest, encoding="utf-8").read())
    ok_all = True

    def check(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    check("merge has every run", not qc["missing_runs"] and not qc["errors"],
          f"merged {qc['n_merged']}/{qc['n_expected']} (phase {man['phase']})")
    b0 = U.b_col(0.0)
    rates = {}
    for r in man["runs"]:
        rid, kind = r["run_id"], r["kind"]
        meta = json.loads(str(z[f"{rid}__meta_json"][()]))
        info = meta["info"]
        q = qc["runs"][rid]
        check(f"{rid}: CUDA device", bool(q.get("gpu_name")) and q.get("device") == "gpu", str(q.get("gpu_name")))
        for s in (["_A", "_B"] if kind == "locality_pair" else [""]):
            Sp = z[f"{rid}__S_powder{s}"]
            check(f"{rid}{s}: G1 S(b=0) == 1", bool(np.all(Sp[:, :, b0] == 1.0)))
            if kind != "lattice":
                c = z[f"{rid}__counters{s}"].sum(0)
                cd = dict(zip(S.CELL_COUNTERS, map(int, c)))
                check(f"{rid}{s}: zero violations", cd["cell_violations"] == 0 and cd["outside_violations"] == 0,
                      f"wall_rejects={cd['wall_rejects']} tunnel_blocks={cd['tunnel_blocks']} "
                      f"soma->proc={cd['soma_to_process']}")
        if kind == "locality_pair":
            enc, div = z[f"{rid}__enc_count"], z[f"{rid}__diverged"]
            check(f"{rid}: identity violations 0, diverged <= encounters",
                  int(z[f"{rid}__identity_violations"].sum()) == 0 and bool((div <= enc).all()),
                  f"P_enc={np.round(enc.sum(0) / z[f'{rid}__n_walkers'].sum(), 3).tolist()}")
        elif kind == "lattice":
            T = dict(zip(S.LATTICE_TALLIES, map(int, z[f"{rid}__lattice_tallies"].sum(0))))
            kp = T["cross_out_accepted"] / (T["steps_inside"] * info["ts_ms"]) * 1e3
            kt = info["k_true_s"]
            tol = 4 / math.sqrt(max(T["cross_out_accepted"], 1)) + 0.02
            check(f"{rid}: lattice k_phys vs k_true", (kp == 0 if kt == 0 else abs(kp / kt - 1) < tol),
                  f"k_phys={kp:.2f} k_true={kt} Eq5-label={info['k_eq5_label_s']:.2f} s^-1")
        else:
            g = info.get("geometry", {})
            if g.get("V_soma_um3") is not None and g.get("V_um3"):
                f0 = g["V_soma_um3"] / g["V_um3"]
                n = int(z[f"{rid}__n_walkers"].sum())
                o0 = z[f"{rid}__soma_occ"][:, 0].sum() / n
                zsc = (o0 - f0) / math.sqrt(max(f0 * (1 - f0), 1e-12) / n)
                check(f"{rid}: uniform start (soma fraction t=0)", abs(zsc) < 4 or f0 in (0.0, 1.0),
                      f"expected {f0:.4f} got {o0:.4f} z={zsc:.1f}")
        if q.get("elapsed_s") and q.get("walker_steps"):
            rates.setdefault(kind, []).append(q["walker_steps"] / q["elapsed_s"])
    # DESIGN §6 sizing: projected production batch-mean SE at the nine shells <= sigma_m / 20 (pilot runs, nb >= 4)
    nine = np.zeros((U.N_PAIRS, U.N_B), bool)
    for ps, pl in U.PROTOCOLS.values():
        for p_, bc in U.nine_shell_columns(ps, pl):
            nine[p_, bc] = True
    for r in man["runs"]:
        if r["kind"] in ("voxel", "convergence") and r["n_batches"] >= 4:
            Sp = z[f"{r['run_id']}__S_powder"]
            nw = z[f"{r['run_id']}__n_walkers"]
            sd_walker_equiv = Sp.std(0, ddof=1) * np.sqrt(nw.mean())        # per-walker SD equivalent
            se_prod = sd_walker_equiv / np.sqrt(16 * 65536)
            worst = float(se_prod[nine].max())
            check(f"{r['run_id']}: projected production SE <= sigma_m/20", worst <= U.SIGMA_M / 20,
                  f"{worst:.2e} vs {U.SIGMA_M / 20:.2e} (if FAIL: stop and tell the lead; walkers may be resized "
                  f"before production per DESIGN §6)")
    print("throughput (walker-steps/s, includes geometry build and host reduction):",
          {k: f"{min(v):.3g}" for k, v in rates.items()})
    if rates:
        slow = min(min(v) for v in rates.values())
        per_kind = {k: min(v) for k, v in rates.items()}
        worst_run_min = 0.0
        total_s = 0.0
        for r in prod["runs"]:
            rate = next((per_kind[k] for k in (r["kind"], "voxel", "preflight", "convergence") if k in per_kind), slow)
            steps = r["n_batches"] * r["walkers_per_batch"] * round(57.0 / (r["ts_us"] * 1e-3))
            steps *= 2 if r["kind"] == "locality_pair" else 1
            t = steps / rate
            total_s += t
            worst_run_min = max(worst_run_min, t / 60)
        print(f"projected production: {total_s / 3600:.2f} GPU-h total, longest single run {worst_run_min:.1f} min, "
              f"{prod['n_tasks']} tasks (~{total_s / 60 / prod['n_tasks']:.0f} min each)")
        if man["phase"] == "pilot":   # DESIGN §6 / runbook: sizing is decided on pilot rates only
            check("sizing rule: longest run x2 <= --max-minutes 100", worst_run_min * SAFETY <= MAX_MINUTES,
                  "if FAIL: production still resumes (runner exit 2, resubmit), but ask the lead to re-pack")
            check("projected production <= 24 GPU-h", total_s / 3600 <= 24.0, "if FAIL: stop, return pilot files")
        else:
            print("INFO  projection above is from tiny preflight batches incl. JIT compile; sizing is judged on the pilot")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
