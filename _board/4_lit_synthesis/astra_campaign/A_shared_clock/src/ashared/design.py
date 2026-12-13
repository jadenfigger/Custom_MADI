"""Frozen design: case IDs, stage codes, noiseless signals and task lists."""
from __future__ import annotations

import itertools

import numpy as np

from . import model, physics

STAGES = {
    "verification": 1,
    "calibration": 2,
    "null_test": 3,
    "production": 4,
    "noise_0.002": 5,
    "noise_0.008": 6,
    "mixture": 7,
    "relaxation": 8,
    "sensitivity": 9,
    "matched_null": 10,
    "bootstrap": 11,
    "null_relaxation": 12,
}


def primary_cases(cfg):
    g = cfg["primary_grid"]
    cases = []
    for L, D, b1, b2, (ai, ang) in itertools.product(g["L_um"], g["D_um2_per_ms"], g["break1_frac"], g["break2_frac"], enumerate(g["angle_triples_deg"])):
        cid = f"P_L{L}_D{int(D)}_b{b1}_a{ai}"
        cases.append({"case_id": cid, "L": float(L), "D": float(D), "breaks": (b1, b2), "angles": tuple(ang), "angle_index": ai})
    cases.sort(key=lambda c: c["case_id"])
    for idx, c in enumerate(cases):
        c["case_index"] = idx
    return cases


def null_strata(cfg):
    n = cfg["nulls"]
    out = []
    for f in n["f"]:
        for k in n["k"]:
            out.append({"case_id": f"N_f{f}_k{k}", "kind": "two_state", "f": f, "k": k})
    out.append({"case_id": "N_const", "kind": "constant", "value": n["constant_value"]})
    for idx, c in enumerate(out):
        c["case_index"] = idx
    return out


def sensitivity_cases(cfg):
    return [{"case_id": f"S_alpha{a}", "alpha": a, "case_index": i} for i, a in enumerate(cfg["sensitivity"]["alpha"])]


def tube_of(case, length_factor=1.0):
    return physics.Tube(case["L"] * length_factor, case["D"], tuple(case["breaks"]), tuple(case["angles"]))


def tube_signal(cfg, case, length_factor=1.0):
    r = physics.signal(tube_of(case, length_factor), cfg["filters"], cfg["times_ms"], tol=cfg["series"]["max_channel_error"], n_min=cfg["series"]["n_min"])
    return r["M"], r


def null_signal(cfg, stratum):
    t = cfg["times_ms"]
    n = cfg["nulls"]
    if stratum["kind"] == "constant":
        return model.constant_signal(stratum["value"], t)
    return model.two_state_signal(stratum["f"], stratum["k"], n["state_a_response"], n["state_b_response"], t)


def noiseless(cfg, stage, case):
    """Noiseless 3x3xT signal for a (stage, case) pair. Relaxation is applied downstream."""
    if stage in ("calibration", "null_test", "null_relaxation"):
        return null_signal(cfg, case)
    if stage == "sensitivity":
        return model.sensitivity_signal(cfg, case["alpha"], cfg["times_ms"])
    if stage == "mixture":
        w = cfg["mixture"]["weight"]
        M1, _ = tube_signal(cfg, case)
        M2, _ = tube_signal(cfg, case, cfg["mixture"]["length_factor"])
        return w * M1 + (1 - w) * M2
    if stage == "matched_null":
        return case["matched_signal"]
    M, _ = tube_signal(cfg, case)
    return M


def task_list(cfg):
    """All production tasks in fixed order. Each task = one shard."""
    pc = primary_cases(cfg)
    ns = null_strata(cfg)
    tasks = []
    nz = cfg["noise"]
    for c in ns:
        tasks.append(dict(stage="calibration", case=c, n_draws=cfg["nulls"]["calibration_draws"], sigma=nz["primary_sigma"], variant="homo"))
    for c in ns:
        tasks.append(dict(stage="null_test", case=c, n_draws=cfg["nulls"]["test_draws"], sigma=nz["primary_sigma"], variant="homo"))
    for c in pc:
        tasks.append(dict(stage="production", case=c, n_draws=nz["primary_draws"], sigma=nz["primary_sigma"], variant="homo"))
    for s in nz["secondary_sigmas"]:
        for c in pc:
            tasks.append(dict(stage=f"noise_{s}", case=c, n_draws=nz["secondary_draws"], sigma=s, variant="homo"))
    for c in pc:
        tasks.append(dict(stage="mixture", case=c, n_draws=cfg["mixture"]["draws"], sigma=cfg["mixture"]["sigma"], variant="homo"))
    for c in pc:
        tasks.append(dict(stage="relaxation", case=c, n_draws=cfg["relaxation"]["draws"], sigma=cfg["relaxation"]["sigma"], variant="relax"))
    for c in ns:
        tasks.append(dict(stage="null_relaxation", case=c, n_draws=cfg["relaxation"]["draws"], sigma=cfg["relaxation"]["sigma"], variant="relax"))
    for c in sensitivity_cases(cfg):
        tasks.append(dict(stage="sensitivity", case=c, n_draws=cfg["sensitivity"]["draws"], sigma=nz["primary_sigma"], variant="homo"))
    for c in pc:
        tasks.append(dict(stage="matched_null", case=c, n_draws=cfg["withheld"]["matched_null_draws"], sigma=nz["primary_sigma"], variant="homo"))
    for t in tasks:
        t["shard_id"] = f"{STAGES[t['stage']]:02d}_{t['stage']}__{t['case']['case_id']}"
    return tasks
