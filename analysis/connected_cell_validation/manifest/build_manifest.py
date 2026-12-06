"""Build the preflight, pilot and production manifests (lead-owned). Deterministic: no timestamps, no RNG.

    python manifest/build_manifest.py            # writes manifest_preflight.json, manifest_pilot.json, manifest_v1.json

Matched parameters are solved here from exact closed-form volumes (Role 1 `exact_volume_area`) and written into
the manifest, so Sol never re-solves them. Run seeds follow DESIGN §6 (ccv.simulate.run_seed_for).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))

from ccv import morphologies as M  # noqa: E402
from ccv.geometry import exact_volume_area  # noqa: E402
from ccv.simulate import run_seed_for  # noqa: E402

WPB = 65536            # walkers per batch (production)
NB = 16                # batches per run (production)
TARGET_UNITS_PER_TASK = 8.0
D_LIST = (3.0, 2.0)
D_ENC = (1.0, 3.0, 7.5, 15.0, 30.0, 60.0)
K_TRUE = (0.0, 10.0, 30.0, 60.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(x):
    return (f"{x:g}").replace(".", "p")


def radial_spec(R_s, n_p, r_p, ell):
    return {"builder": "radial", "kwargs": {"R_s": R_s, "n_p": n_p, "r_p": r_p, "ell_p": ell}}


def exact_V(spec):
    g = M.radial(**spec["kwargs"], n_est=2000) if spec["builder"] == "radial" else M.sphere(**spec["kwargs"])
    v = exact_volume_area(g)
    assert v is not None, spec
    return float(v[0]), g


def solve_ell(R_s, n_p, r_p, V_target):
    """Exact volume is affine in ell for straight non-overlapping processes: two evaluations + check."""
    v1, _ = exact_V(radial_spec(R_s, n_p, r_p, 60.0))
    v2, _ = exact_V(radial_spec(R_s, n_p, r_p, 100.0))
    ell = 60.0 + (V_target - v1) * 40.0 / (v2 - v1)
    v, _ = exact_V(radial_spec(R_s, n_p, r_p, ell))
    assert abs(v / V_target - 1) < 1e-9, (v, V_target)
    return float(ell)


def morphology_table():
    """id -> (spec, labels). Matched quantities solved from exact volumes."""
    t = {}
    for R in (4.0, 5.0, 6.0, 8.0):
        t[f"sph_R{fmt(R)}"] = ({"builder": "sphere", "kwargs": {"R": R}}, {"group": "compact"})
    for ell in (10.0, 20.0, 40.0, 80.0, 160.0):
        t[f"rad_thick_l{fmt(ell)}"] = (radial_spec(6.0, 6, 1.0, ell), {"group": "ell_series"})
    V40, g40 = exact_V(radial_spec(6.0, 6, 1.0, 40.0))
    V_soma = 4.0 / 3.0 * math.pi * 6.0 ** 3
    R_match = (3.0 * V40 / (4.0 * math.pi)) ** (1.0 / 3.0)
    t["sph_match"] = ({"builder": "sphere", "kwargs": {"R": R_match}}, {"group": "matched_volume"})
    t["rad_thin"] = (radial_spec(6.0, 12, 0.5, solve_ell(6.0, 12, 0.5, V40)), {"group": "matched_volume"})
    t["small_soma"] = (radial_spec(4.0, 6, 1.0, solve_ell(4.0, 6, 1.0, V40)), {"group": "matched_volume"})
    # audit m3: solve lambda once here (stochastic ownership estimator) and freeze it, so Sol builds a
    # deterministic geometry with the plain `branched` builder (prims independent of numpy RNG streams).
    gb = M.branched_matched(R_s=6.0, target_process_volume_um3=V40 - V_soma, n_est=1_000_000)
    lam = round(float(gb.meta["lam_um"]), 6)
    t["branched"] = ({"builder": "branched",
                      "kwargs": {"R_s": 6.0, "n_primary": 4, "radii": [1.0, 0.8, 0.6], "lengths": [lam, lam, lam],
                                 "angle_deg": 35.0, "n_est": 1_000_000}},
                     {"group": "matched_volume", "lam_um": lam, "target_V_process_um3": V40 - V_soma,
                      "solve_V_process_um3": float(gb.meta["V_process_um3"]), "solve_V_SE": float(gb.meta["V_SE"])})
    t["cap_thick_l40"] = ({"builder": "capped_twin", "kwargs": {"gap": 0.5}, "of": t["rad_thick_l40"][0]},
                          {"group": "capped", "twin_of": "rad_thick_l40"})
    t["cap_thin"] = ({"builder": "capped_twin", "kwargs": {"gap": 0.5}, "of": t["rad_thin"][0]},
                     {"group": "capped", "twin_of": "rad_thin"})
    t["caps_iso"] = ({"builder": "isolated_capsules", "kwargs": {"r": 1.0, "ell": 40.0, "n": 1}},
                     {"group": "process_only"})
    t["rad_thick_l40"][1]["matched_volume"] = True
    anchors = {"V_anchor_um3": V40, "V_soma_R6_um3": V_soma, "R_match_um": R_match}
    return t, anchors


def run(run_id, kind, morphology, D, ts_us=1.0, nb=NB, wpb=WPB, **extra):
    r = {"run_id": run_id, "kind": kind, "morphology": morphology, "D": float(D), "ts_us": float(ts_us),
         "n_batches": int(nb), "walkers_per_batch": int(wpb), "seed": run_seed_for(run_id),
         "pair_id": extra.pop("pair_id", None), "task": -1}
    r.update(extra)
    return r


def cost(r):
    c = (1.0 / r["ts_us"]) * r["n_batches"] * r["walkers_per_batch"] / (NB * WPB)
    return 2.0 * c if r["kind"] == "locality_pair" else c


def pack(runs, target=TARGET_UNITS_PER_TASK):
    """Deterministic longest-processing-time packing into ceil(total/target) tasks."""
    total = sum(cost(r) for r in runs)
    n_tasks = max(1, math.ceil(total / target - 1e-9))
    loads = [0.0] * n_tasks
    for r in sorted(runs, key=lambda r: (-cost(r), r["run_id"])):
        k = min(range(n_tasks), key=lambda i: (loads[i], i))
        r["task"] = k
        r["cost_units"] = cost(r)
        loads[k] += cost(r)
    return n_tasks, loads


def production(table):
    runs = []
    for D in D_LIST:
        dl = fmt(D)
        for mid, (spec, lab) in table.items():
            pid = None
            if lab.get("twin_of"):
                pid = f"twin_{lab['twin_of']}_D{dl}"
            elif mid in ("rad_thick_l40", "rad_thin"):
                pid = f"twin_{mid}_D{dl}"
            runs.append(run(f"vox_{mid}_D{dl}", "voxel", spec, D, pair_id=pid, labels=dict(lab, morph_id=mid)))
        for variant in ("extent", "connectivity"):
            for d in D_ENC:
                rid = f"loc_{variant}_d{fmt(d)}_D{dl}"
                runs.append(run(rid, "locality_pair",
                                {"builder": "locality_pair", "kwargs": {"variant": variant, "d_enc": d}},
                                D, pair_id=rid, labels={"variant": variant, "d_enc": d}))
    for mid in ("rad_thick_l40", "rad_thin"):
        for ts in (0.5, 0.25):
            runs.append(run(f"conv_{mid}_ts{fmt(ts)}_D3", "convergence", table[mid][0], 3.0, ts_us=ts,
                            pair_id=f"conv_{mid}_D3", labels={"morph_id": mid, "ts_ref_run": f"vox_{mid}_D3"}))
    for k in K_TRUE:
        runs.append(run(f"lat_k{fmt(k)}_D3", "lattice", {"builder": "lattice", "kwargs": {"R": 5.0, "a": 10.5}},
                        3.0, k_true_s=k, pair_id="lattice_D3", labels={"explicit_ecs": True}))
    return runs


def preflight(table):
    return [
        run("pre_sph_R5_D3", "preflight", table["sph_R5"][0], 3.0, nb=2, wpb=16384),
        run("pre_rad_thick_l40_D3", "preflight", table["rad_thick_l40"][0], 3.0, nb=2, wpb=16384),
        run("pre_loc_extent_d7p5_D3", "locality_pair",
            {"builder": "locality_pair", "kwargs": {"variant": "extent", "d_enc": 7.5}}, 3.0, nb=2, wpb=8192),
        run("pre_lat_k30_D3", "lattice", {"builder": "lattice", "kwargs": {"R": 5.0, "a": 10.5}}, 3.0,
            nb=2, wpb=8192, k_true_s=30.0),
    ]


def pilot(table):
    rot = {"builder": "rotated", "kwargs": {"seed": 20261206}, "of": table["rad_thick_l40"][0]}
    return [
        run("pil_rad_thick_l40_D3", "voxel", table["rad_thick_l40"][0], 3.0, nb=4),
        run("pil_rot_rad_thick_l40_D3", "voxel", rot, 3.0, nb=4, pair_id="G7_rotation"),
        run("pil_sph_R6_D3", "voxel", table["sph_R6"][0], 3.0, nb=4),
        run("pil_branched_D3", "voxel", table["branched"][0], 3.0, nb=4),
        run("pil_rad_thick_l160_D2", "voxel", table["rad_thick_l160"][0], 2.0, nb=4),
        run("pil_loc_extent_d7p5_D3", "locality_pair",
            {"builder": "locality_pair", "kwargs": {"variant": "extent", "d_enc": 7.5}}, 3.0, nb=4),
        run("pil_loc_connectivity_d1_D3", "locality_pair",
            {"builder": "locality_pair", "kwargs": {"variant": "connectivity", "d_enc": 1.0}}, 3.0, nb=4),
        run("pil_conv_rad_thick_l40_ts0p25_D3", "convergence", table["rad_thick_l40"][0], 3.0, ts_us=0.25, nb=2),
        run("pil_lat_k30_D3", "lattice", {"builder": "lattice", "kwargs": {"R": 5.0, "a": 10.5}}, 3.0, nb=4,
            k_true_s=30.0),
    ]


def write(phase, runs, anchors, out, n_tasks=None):
    if n_tasks is None:
        n_tasks, loads = pack(runs)
    else:
        loads = None
        for r in runs:
            r["task"] = 0
            r["cost_units"] = cost(r)
    m = {
        "manifest_version": f"ccv-v1-{phase}",
        "schema_version": 1,
        "phase": phase,
        "design_version": "DESIGN v1",
        "design_sha256": sha(STUDY / "DESIGN.md"),
        "interfaces_sha256": sha(STUDY / "INTERFACES.md"),
        "frozen": "2026-12-06",
        "anchors": anchors,
        "cost_unit": "1 unit = 16 batches x 65536 walkers x 57000 steps (5.98e10 walker-steps); locality x2",
        "total_cost_units": sum(cost(r) for r in runs),
        "task_loads_units": loads,
        "n_tasks": n_tasks,
        "runs": sorted(runs, key=lambda r: (r["task"], r["run_id"])),
    }
    text = json.dumps(m, indent=1, sort_keys=True) + "\n"
    out.write_bytes(text.encode("utf-8"))
    print(f"{out.name}: {len(runs)} runs, {n_tasks} tasks, {m['total_cost_units']:.2f} units, "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    table, anchors = morphology_table()
    write("preflight", preflight(table), anchors, HERE / "manifest_preflight.json", n_tasks=1)
    write("pilot", pilot(table), anchors, HERE / "manifest_pilot.json", n_tasks=1)
    write("production", production(table), anchors, HERE / "manifest_v1.json")
