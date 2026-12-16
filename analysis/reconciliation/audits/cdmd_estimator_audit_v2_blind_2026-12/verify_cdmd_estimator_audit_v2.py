"""Blind independent verifier for the CDMD voxel-level estimator audit v2 (analysis/2026-12-14_cdmd_estimator_audit_v2).

Written by a blind auditor from prereg.md (lines 1-334, before the deviation log), MANIFEST.md, config/, src/ and
run_stage.py only. It does NOT import the study's src/ modules or its verifier: every quantity is recomputed here
from the raw job files (Class 1), the stored fits, the libraries and the reference CSVs with independent numpy code.
The reused repo package `madi` is imported only for (a) the V2/V3 reproduction spot-check (madi.fitters.bayes_fit,
which the study names as the implementation of those variants) and nothing else.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_cdmd_estimator_audit_v2.py
Options: --skip-tests (do not run pytest), --skip-v23 (skip the bayes_fit spot check).

Outputs (in this folder):
  verify_output.txt                log of every check (also printed)
  independent_tables.json          all recomputed tables (for the Step 2 claim diff)
  independent_branches.json        one verdict per preregistered branch, with numbers and sources
                                   (never overwritten: a rerun writes independent_branches_rerun.json)
Files under data/subjects/** are out of the audit scope and are never opened; their hashes are compared only
for internal consistency across jobs (same file, same hash everywhere).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
STUDY = REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2"
RAW = STUDY / "raw"
CFGP = STUDY / "config/audit_config.json"
CFG = json.loads(CFGP.read_text(encoding="utf-8"))
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
LIB0 = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
FITS = REPO / "analysis/cdmd_cohort/finegrid/fits"
CSV_FIRST = REPO / "analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv"
CSV_REP = REPO / "analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv"
SIGMA_CSV = REPO / "analysis/cdmd_cohort/outputs/sigma/sigma_summary.csv"
SIGMA_M = 0.010934
REGIONS = ["cortical_GM", "caudate", "putamen", "cerebellar_cortex"]
RIDX = {"cortical_GM": 0, "caudate": 1, "putamen": 2, "hippocampus": 3, "cerebellar_cortex": 4}
ARMS = ["A1_D19", "A2_D49"]
TRIPLES = {"A1_D19": (19, [2400, 4750, 6000]), "A2_D49": (49, [2300, 4250, 6750]),
           "A8_all": None}
NDIR = {"A1_D19": {"2400": 64, "4750": 64, "6000": 64}, "A2_D49": {"2300": 32, "4250": 64, "6750": 64}}
FIRST = [f"sub-{n:03d}" for n in range(1, 15)]
REPS = [f"sub-{n:03d}" for n in range(1, 8)]
ALL = [(s, "ses-01") for s in FIRST] + [(s, "ses-02") for s in REPS]
IV_A = CFG["interventions"]["stage_A"]
IV_B = CFG["interventions"]["stage_B_extra"]
MARGIN = CFG["rdr_margins"]
PL = "prereg.md"   # line references below are into STUDY/prereg.md

LOG: list[str] = []
FAILS: dict[str, list[str]] = {"A_integrity": [], "B_integrity": []}
TABLES: dict = {}


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def fail(stage, msg):
    FAILS[f"{stage}_integrity"].append(msg)
    log(f"  [FAIL:{stage}] {msg}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO).as_posix()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def opp_count(a1, a2, keep=None):
    """A1/A2 opposite pairs: pairs (i<j) with (A1_i - A1_j)(A2_i - A2_j) < 0 (ties are not opposite)."""
    a1, a2 = np.asarray(a1, float), np.asarray(a2, float)
    ids = range(len(a1)) if keep is None else keep
    return int(sum((a1[i] - a1[j]) * (a2[i] - a2[j]) < 0 for i, j in itertools.combinations(ids, 2)))


def lopo(a1, a2):
    """Leave-one-person-out range of the opposite count (13 people, 78 pairs each)."""
    v = [opp_count(a1, a2, [i for i in range(len(a1)) if i != p]) for p in range(len(a1))]
    return [int(min(v)), int(max(v))]


def logsumexp(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


# ============================================================================ independent candidates / posterior

class Cand:
    """Candidates built directly from the library arrays (no madi code): v_i in [0.40, 0.99], no free water,
    quadrature weights = the library 'weights'; geometry = unique (rho, V), sorted lexicographically."""

    def __init__(self, lib: Path, Delta: int, bvals: list[int]):
        z = np.load(lib)
        ok = (z["vis"] >= 0.40) & (z["vis"] <= 0.99) & ~z["is_free_water"]
        bl = [float(b) for b in z["b_values"]]
        di = [float(d) for d in z["pair_Deltas"]].index(float(Delta))
        cols = [di * len(bl) + bl.index(float(b)) for b in bvals]
        self.L = z["vectors"][ok][:, cols].astype(float)
        self.k, self.rho, self.V = z["kios"][ok], z["rhos"][ok], z["Vs"][ok]
        self.vi = z["vis"][ok]
        self.q = z["weights"][ok].astype(float)
        self.n = int(ok.sum())
        g, gix = np.unique(np.c_[self.rho, self.V], axis=0, return_inverse=True)
        self.gix = gix.ravel()
        self.G = len(g)
        order = np.lexsort((self.k, self.gix))
        self.order = order
        self.nk = self.n // self.G
        gk = self.k[order].reshape(self.G, self.nk)
        self.kgrid = gk
        self.geom_vi = (self.rho * self.V * 1e-6)[order].reshape(self.G, self.nk)[:, 0]
        fw = z["is_free_water"]
        self.fw_vec = z["vectors"][fw][:, cols].astype(float)


def np_logw(m, L, q, sigma=SIGMA_M):
    d = m[:, None, :] - L[None, :, :]
    return np.log(q)[None, :] - (d * d).sum(-1) / (2 * sigma ** 2)


def np_post(m, c: Cand, sigma=SIGMA_M, L=None):
    """Posterior means (k, rho, V, vi) with the direct-difference SSE (independent of the study's expansion)."""
    lw = np_logw(np.atleast_2d(m), c.L if L is None else L, c.q, sigma)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    w /= w.sum(1, keepdims=True)
    return w @ np.c_[c.k, c.rho, c.V, c.vi]


def np_geom(m, c: Cand, sigma=SIGMA_M):
    """Geometry log-posterior (normalized) and mu_g = E[k | g, y], geometry order = c.order grouping."""
    lw = np_logw(np.atleast_2d(m), c.L, c.q, sigma)[:, c.order].reshape(len(np.atleast_2d(m)), c.G, c.nk)
    tot = logsumexp(lw.reshape(lw.shape[0], -1), 1)
    lg = logsumexp(lw, 2)
    mu = (np.exp(lw - lg[:, :, None]) * c.kgrid[None]).sum(2)
    return lg - tot[:, None], mu


def apply_iv(name, m, bvals):
    m = np.array(m, float)
    if name == "reference":
        return m
    tag, op = name.split("_", 1)
    kind = "add" if op.startswith("add") else "frac"
    val = float(op[len(kind):])
    if tag == "baseline":
        return m / (1.0 + val)
    if tag == "all":
        return m + val
    j = {"hiB": int(np.argmax(bvals)), "s0": 0, "s1": 1}[tag]
    if kind == "add":
        m[:, j] += val
    else:
        m[:, j] *= (1.0 + val)
    return m


# ============================================================================ independent stratified order

def radical_inverse(n):
    i = np.arange(n, dtype=np.int64)
    r = np.zeros(n)
    f = 0.5
    while i.any():
        r += f * (i & 1)
        i >>= 1
        f *= 0.5
    return np.argsort(r, kind="stable")


def strat_order(ras, ny, nz):
    x, y, z = ras // (ny * nz), (ras // nz) % ny, ras % nz
    sx = (x >= np.median(x)).astype(int)
    sy = (y >= np.median(y)).astype(int)
    sz = np.searchsorted(np.quantile(z, [0.25, 0.5, 0.75]), z, side="right")
    st = (sx * 2 + sy) * 4 + sz
    qs = []
    for s in range(16):
        pos = np.flatnonzero(st == s)
        pos = pos[np.argsort(ras[pos], kind="stable")]
        qs.append(pos[radical_inverse(len(pos))])
    L = max(len(q) for q in qs)
    out = [q[i] for i in range(L) for q in qs if i < len(q)]
    return np.asarray(out, np.int64)


def infer_grid(ras_in_order):
    """(ny, nz) of the RAS-canonical grid, inferred only from the stored voxel order (the grid itself lives under
    data/subjects/**, out of scope). Unique solution required."""
    head = ras_in_order[:64]
    hits = []
    for nz in range(30, 200):
        zz = ras_in_order % nz
        sz = np.searchsorted(np.quantile(zz, [.25, .5, .75]), head % nz, side="right")
        if not np.all(sz == np.arange(64) % 4):
            continue
        for ny in range(40, 300):
            xx, yy = ras_in_order // (nz * ny), (ras_in_order // nz) % ny
            st = ((head // (nz * ny) >= np.median(xx)) * 2 + ((head // nz) % ny >= np.median(yy))) * 4 + sz
            if np.all(st == np.arange(64) % 16):
                hits.append((ny, nz))
    return hits


# ============================================================================ helpers for raw files

def npz(p, keys=None):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in (keys or z.files)}


def nonfinite(arrs: dict) -> dict:
    out = {}
    for k, v in arrs.items():
        if v.dtype.kind == "f":
            n = int((~np.isfinite(v)).sum())
            if n:
                out[k] = n
    return out


def stored(sub, ses, arm):
    return npz(FITS / f"{sub}_{ses}_{arm}.npz", ["ras_idx", "region", "mean_kio", "mean_rho", "mean_V", "mean_vi"])


# ============================================================================ 0. integrity / hashes / jobs

def expected_jobs():
    e = {}
    e["A/noise"] = {f"{s}_{ses}" for s, ses in ALL}
    e["A/replay"] = {f"{s}_{ses}_{a}" for s, ses in ALL for a in ARMS}
    e["A/perturb"] = {f"{s}_ses-01_{a}" for s in FIRST for a in ARMS}
    vs = CFG["sampling"]["validation_subjects"]
    e["A/validate"] = {f"{s}_ses-01_{a}" for s in vs for a in ARMS}
    e["A/fullmask"] = {f"{s}_ses-01_{a}" for s in FIRST if s not in vs for a in ARMS}
    e["A/controls"] = {"controlsA"}
    e["B/perturb_cortex"] = set(e["A/perturb"])
    e["B/perturb_controls"] = set(e["A/perturb"])
    e["B/perturb_repeat"] = {f"{s}_ses-02_{a}" for s in REPS for a in ARMS}
    e["B/step3"] = {f"{s}_ses-01" for s in FIRST}
    e["B/variants"] = set(e["A/replay"])
    e["B/controls"] = {"controlsB"}
    e["B/erosion"] = set(e["A/noise"])
    return e


def code_sha_now():
    h = hashlib.sha256()
    for r in ["src/core.py", "src/attribution.py", "src/variants.py", "src/controls.py", "run_stage.py"]:
        h.update(r.encode())
        h.update((STUDY / r).read_bytes())
    return h.hexdigest()


def check_integrity():
    log("\n=== 0. Input integrity, job completeness, provenance")
    res = {"missing": [], "extra": [], "nonfinite": {}, "hash": {}, "code_sha_by_folder": {},
           "config_sha_by_folder": {}, "subjects_hash_consistency": None}
    exp = expected_jobs()
    lib_sha, lib0_sha, cfg_sha = sha256(LIB), sha256(LIB0), sha256(CFGP)
    code_now = code_sha_now()
    res["hash"].update(library=lib_sha, original_library=lib0_sha, config_now=cfg_sha, code_now=code_now,
                       sigma_summary=sha256(SIGMA_CSV), csv_first=sha256(CSV_FIRST), csv_repeat=sha256(CSV_REP))
    fit_sha = {}
    noise_sha = {}
    seen_subject_hash: dict[str, set] = {}
    n_subject_inputs = 0
    for folder, keys in exp.items():
        stage = folder[0]
        d = RAW / folder
        have = {p.stem for p in d.glob("*.json")} if d.is_dir() else set()
        for k in sorted(keys - have):
            log(f"[MISSING] {rel(d / (k + '.json'))}")
            res["missing"].append(f"{folder}/{k}")
            fail(stage, f"missing job {folder}/{k}")
        for k in sorted(have - keys):
            res["extra"].append(f"{folder}/{k}")
            fail(stage, f"extra job {folder}/{k}")
        codes, cfgs = set(), set()
        for k in sorted(have & keys):
            js = d / f"{k}.json"
            meta = jload(js)
            pz = d / f"{k}.npz"
            if not pz.is_file():
                log(f"[MISSING] {rel(pz)}")
                fail(stage, f"missing npz {folder}/{k}")
                continue
            if sha256(pz) != meta.get("npz_sha256"):
                fail(stage, f"{folder}/{k}: npz hash != recorded npz_sha256")
            prov = meta.get("provenance", {})
            codes.add(prov.get("code_sha256"))
            cfgs.add(prov.get("config_sha256"))
            if prov.get("library_sha256") != lib_sha:
                fail(stage, f"{folder}/{k}: library hash mismatch")
            tf = meta.get("trust_floor_guard", {})
            if tf.get("calls", 0) != 0:
                fail(stage, f"{folder}/{k}: trust-floor calls = {tf.get('calls')}")
            if "n_candidates" in meta:
                nc = meta["n_candidates"]
                vals = nc.values() if isinstance(nc, dict) else [nc]
                if any(v != 74613 for v in vals) or meta.get("expected_candidates") != 74613:
                    fail(stage, f"{folder}/{k}: candidate count {nc} (expected 74613)")
            if folder not in ("A/noise", "B/erosion") and folder.split("/")[1] not in ("controls",):
                if not tf.get("guard_active"):
                    fail(stage, f"{folder}/{k}: trust-floor guard not active")
            for name, h in prov.get("inputs", {}).items():
                if name in ("sigma_summary",):
                    if h != res["hash"]["sigma_summary"]:
                        fail(stage, f"{folder}/{k}: sigma_summary hash mismatch")
                elif name == "original_library":
                    if h != lib0_sha:
                        fail(stage, f"{folder}/{k}: original library hash mismatch")
                elif name == "noise" or name.startswith("noise_"):
                    if name == "noise":
                        s, ses = meta["sub"], meta["ses"]
                    else:
                        s, ses = name[6:13], name[14:]
                    p = RAW / "A/noise" / f"{s}_{ses}.npz"
                    noise_sha.setdefault(p, sha256(p))
                    if h != noise_sha[p]:
                        fail(stage, f"{folder}/{k}: noise npz hash mismatch ({name})")
            # stored fits: 'stored_fit' (replay) is the arm's own fit; every other 'stored_*' name is the A1 fit
            # (core.load_scan_arm records the A1 voxel-list file under stored_<arm>; erosion/noise under stored_A1)
            for name, h in prov.get("inputs", {}).items():
                if name.startswith("stored"):
                    sub, ses = meta.get("sub"), meta.get("ses", "ses-01")
                    arm = meta["arm"] if name == "stored_fit" else "A1_D19"
                    p = FITS / f"{sub}_{ses}_{arm}.npz"
                    fit_sha.setdefault(p, sha256(p))
                    if h != fit_sha[p]:
                        fail(stage, f"{folder}/{k}: stored-fit hash mismatch ({name})")
                elif not (name in ("sigma_summary", "original_library", "noise") or name.startswith("noise_")):
                    n_subject_inputs += 1
                    key = f"{meta.get('sub')}|{meta.get('ses', 'ses-01')}|{name}"
                    seen_subject_hash.setdefault(key, set()).add(h)
            arrs = npz(pz)
            nf = nonfinite(arrs)
            if nf:
                res["nonfinite"][f"{folder}/{k}"] = nf
        res["code_sha_by_folder"][folder] = sorted(c for c in codes if c)
        res["config_sha_by_folder"][folder] = sorted(c for c in cfgs if c)
        log(f"  {folder}: {len(have & keys)}/{len(keys)} jobs; code sha {[c[:10] for c in codes if c]}; "
            f"config sha {[c[:10] for c in cfgs if c]}")
    incons = {k: sorted(v) for k, v in seen_subject_hash.items() if len(v) > 1}
    res["subjects_hash_consistency"] = dict(n_recorded=n_subject_inputs, n_distinct_files=len(seen_subject_hash),
                                            inconsistent=incons)
    log(f"  data/subjects inputs: {n_subject_inputs} hash records over {len(seen_subject_hash)} (scan, input) keys; "
        f"internally inconsistent: {len(incons)}. Re-hashing against the files is OUT OF SCOPE (forbidden path).")
    log(f"  current code sha {code_now[:10]}; current config sha {cfg_sha[:10]}")
    for f, v in res["nonfinite"].items():
        stage = f[0]
        log(f"  non-finite values in {f}: {v}")
        fail(stage, f"non-finite values in {f}: {v}")
    # library candidate count, independently
    z = np.load(LIB)
    res["library_candidates_independent"] = int(((z["vis"] >= .4) & (z["vis"] <= .99) & ~z["is_free_water"]).sum())
    log(f"  independent candidate count from library: {res['library_candidates_independent']}")
    return res


# ============================================================================ tests

def run_tests():
    log("\n=== Tests: python -m pytest -q -p no:cacheprovider analysis/2026-12-14_cdmd_estimator_audit_v2/tests")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "analysis/2026-12-14_cdmd_estimator_audit_v2/tests"], cwd=REPO, env=env,
                       capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
    for l in tail:
        log("  " + l)
    return dict(returncode=r.returncode, summary=tail[-1] if tail else "", wall_s=round(time.time() - t, 1))


# ============================================================================ 1. noise calibration, Jensen bound

def noise_section():
    log("\n=== Stage A 1. Noise calibration and Rician-averaging (Jensen) bound")
    out = {"per_scan": {}, "jensen": {}}
    for s, ses in ALL:
        z = npz(RAW / "A/noise" / f"{s}_{ses}.npz")
        r = dict(sigma_abs=float(z["sigma_abs"]), s0_check_max_rel=float(z["s0_check_max_rel"]),
                 temporal=float(z["sigma_temporal_rel"]), sidecar=float(z["sigma_temporal_sidecar"]),
                 s0_cortex_median=float(z["s0_cortex_median"]))
        r["temporal_rel_diff"] = abs(r["temporal"] / r["sidecar"] - 1)
        r["sigma_abs_recomputed_median_of_pairs"] = float(np.median(z["sigma_abs_pairs"]))
        out["per_scan"][f"{s}_{ses}"] = r
        if r["s0_check_max_rel"] > 1e-4:
            fail("A", f"noise {s}_{ses}: streamed-b0 check {r['s0_check_max_rel']:.2e} > 1e-4")
        if r["temporal_rel_diff"] > 0.05:
            fail("A", f"noise {s}_{ses}: temporal sigma differs from sidecar by {r['temporal_rel_diff']:.3f}")
        if abs(r["sigma_abs_recomputed_median_of_pairs"] - r["sigma_abs"]) > 1e-9 * r["sigma_abs"]:
            fail("A", f"noise {s}_{ses}: sigma_abs != median of pair sigmas")
        if f"{s}_{ses}" in ("sub-009_ses-01", "sub-012_ses-01"):
            shells = {}
            for D, bs in ((19, [2400, 4750, 6000]), (49, [2300, 4250, 6750])):
                for b in bs:
                    sec = z[f"jensen_D{D}_b{b}_second"]
                    noi = z[f"jensen_D{D}_b{b}_shell_noise"]
                    dire = z[f"jensen_D{D}_b{b}_direct"]
                    shells[f"D{D}_b{b}"] = dict(
                        n_dir=int(z[f"jensen_D{D}_b{b}_n"]),
                        q95_ratio=float(np.quantile(np.abs(sec) / noi, 0.95)),
                        q95_gap_over_median_noise=float(np.quantile(np.abs(sec), 0.95) / np.median(noi)),
                        q95_gap_over_q95_noise=float(np.quantile(np.abs(sec), 0.95) / np.quantile(noi, 0.95)),
                        direct_q95_ratio=float(np.quantile(np.abs(dire) / noi, 0.95)))
            out["jensen"][s] = shells
    tr = [v["temporal_rel_diff"] for v in out["per_scan"].values()]
    log(f"  21 scans: max s0 check {max(v['s0_check_max_rel'] for v in out['per_scan'].values()):.2e}; "
        f"temporal vs sidecar rel diff max {max(tr):.4f}, median {np.median(tr):.4f}")
    worst = max(sh["q95_ratio"] for s in out["jensen"].values() for sh in s.values())
    worst2 = max(sh["q95_gap_over_median_noise"] for s in out["jensen"].values() for sh in s.values())
    dire = [sh["direct_q95_ratio"] for s in out["jensen"].values() for sh in s.values()]
    out["jensen_worst_q95_ratio"] = worst
    out["jensen_worst_q95_gap_over_median_noise"] = worst2
    out["jensen_direct_range"] = [min(dire), max(dire)]
    out["jensen_worst_q95_gap_over_q95_noise"] = max(sh["q95_gap_over_q95_noise"] for s in out["jensen"].values() for sh in s.values())
    out["validation_draw"] = dict(replace_false=[int(x) + 1 for x in np.random.default_rng(20261214).choice(14, 2, replace=False)],
                                  default_replace=[int(x) + 1 for x in np.random.default_rng(20261214).choice(14, 2)],
                                  config=CFG["sampling"]["validation_subjects"])
    log(f"  validation-subject draw: replace=False -> {out['validation_draw']['replace_false']} (config "
        f"{out['validation_draw']['config']}); prereg's literal choice(14, 2) -> {out['validation_draw']['default_replace']}")
    out["V4_class1"] = bool(worst <= 0.25 and worst2 <= 0.25)
    for s, sh in out["jensen"].items():
        log(f"  Jensen {s}: " + ", ".join(f"{k} {v['q95_ratio']:.3f}" for k, v in sh.items()))
    log(f"  Jensen bound: worst q95(|gap|/shell noise) = {worst:.3f}; worst q95|gap|/median noise = {worst2:.3f} "
        f"(threshold 0.25; q95 gap / q95 noise {out['jensen_worst_q95_gap_over_q95_noise']:.3f}) => V4 {'Class 1' if out['V4_class1'] else 'Class 2'}; direct estimate range "
        f"{min(dire):.2f}-{max(dire):.2f}")
    return out


# ============================================================================ 2. replay

def replay_section(cands):
    log("\n=== Stage A 2. Step 1 replay (full masks)")
    import pandas as pd
    first = pd.read_csv(CSV_FIRST)
    rep = pd.read_csv(CSV_REP)
    tol = CFG["tolerance"]
    rng = np.random.default_rng(1)
    med = {}            # (sub, ses, arm, region) -> full median k_io (replay)
    pref = {}           # (sub, ses, arm, n) -> cortical prefix median
    ras_order = {}      # (sub, ses) -> {region: ras in study order}
    worst = dict(k=0.0, vi=0.0, rho=0.0, V=0.0, numpy=0.0, stored_file=0.0)
    shell_dev = []
    grid = {}
    for s, ses in ALL:
        for arm in ARMS:
            p = RAW / "A/replay" / f"{s}_{ses}_{arm}"
            z = npz(p.with_suffix(".npz"))
            meta = jload(p.with_suffix(".json"))
            rp, st = z["replay"], z["stored"]
            worst["k"] = max(worst["k"], float(np.abs(rp[:, 0] - st[:, 0]).max()))
            worst["rho"] = max(worst["rho"], float((np.abs(rp[:, 1] - st[:, 1]) / np.abs(st[:, 1])).max()))
            worst["V"] = max(worst["V"], float((np.abs(rp[:, 2] - st[:, 2]) / np.abs(st[:, 2])).max()))
            worst["vi"] = max(worst["vi"], float(np.abs(rp[:, 3] - st[:, 3]).max()))
            # stored column == the stored fit file (independent load and ras mapping)
            sf = stored(s, ses, arm)
            loc = {v: i for i, v in enumerate(sf["ras_idx"])}
            sp = np.array([loc[v] for v in z["ras_idx"]])
            ref = np.c_[sf["mean_kio"][sp], sf["mean_rho"][sp], sf["mean_V"][sp], sf["mean_vi"][sp]]
            worst["stored_file"] = max(worst["stored_file"], float(np.abs(ref - st).max()))
            if not np.array_equal(sf["region"][sp], z["region"]) or not np.array_equal(z["stored_region"], z["region"]):
                fail("A", f"replay {s} {ses} {arm}: region label mismatch")
            # coverage: replay covers exactly the stored voxels of the four regions
            want = np.isin(sf["region"], [RIDX[r] for r in REGIONS])
            if set(sf["ras_idx"][want].tolist()) != set(z["ras_idx"].tolist()) or len(z["ras_idx"]) != want.sum():
                fail("A", f"replay {s} {ses} {arm}: voxel set != stored region voxels")
            # independent numpy posterior on 64 random voxels
            sel = rng.choice(len(rp), 64, replace=False)
            npm = np_post(z["signal"][sel], cands[arm])
            worst["numpy"] = max(worst["numpy"], float(np.abs(npm[:, 0] - rp[sel, 0]).max()))
            # shell counts
            sc = meta["shell_counts"]
            D, bs = TRIPLES[arm]
            got = {str(b): sc[str(D)]["shells"][str(b)] for b in bs}
            want_n = dict(NDIR[arm])
            if (s, ses, arm) == ("sub-002", "ses-02", "A1_D19"):
                want_n["6000"] = 60
            if got != want_n:
                shell_dev.append(f"{s} {ses} {arm}: {got}")
                fail("A", f"unexpected shell counts {s} {ses} {arm}: {got}")
            if [tuple(t) for t in meta["fit_triples"]] != [(8.0, float(D), float(b)) for b in bs]:
                fail("A", f"replay {s} {ses} {arm}: fit_triples/shell order {meta['fit_triples']}")
            for r in REGIONS:
                m = z["region"] == RIDX[r]
                med[(s, ses, arm, r)] = float(np.median(rp[m, 0]))
                if arm == "A1_D19":
                    ras_order.setdefault((s, ses), {})[r] = z["ras_idx"][m]
            c = z["region"] == 0
            for n in (256, 1024, 4096):
                pref[(s, ses, arm, n)] = float(np.median(rp[c, 0][:n]))
            if arm == "A2_D49":
                a1 = npz(RAW / "A/replay" / f"{s}_{ses}_A1_D19.npz", ["ras_idx"])["ras_idx"]
                if not np.array_equal(a1, z["ras_idx"]):
                    fail("A", f"replay {s} {ses}: A1/A2 voxel identity differs")
    log(f"  max |dk| {worst['k']:.2e} (tol 1e-6); vi {worst['vi']:.2e} (1e-9); rho rel {worst['rho']:.2e}; "
        f"V rel {worst['V']:.2e} (1e-9); independent numpy posterior {worst['numpy']:.2e} (1e-8); "
        f"npz 'stored' vs fit files {worst['stored_file']:.2e}")
    for k, t in (("k", tol["replay_kio_abs"]), ("vi", tol["replay_vi_abs"]), ("rho", tol["replay_rho_rel"]),
                 ("V", tol["replay_V_rel"]), ("numpy", tol["independent_numpy_kio_abs"]), ("stored_file", 0.0)):
        if worst[k] > t:
            fail("A", f"replay tolerance {k}: {worst[k]:.3e} > {t}")
    # CSVs
    dmax, n_first, n_rep = 0.0, 0, 0
    for s in FIRST:
        for arm in ARMS:
            for r in REGIONS:
                row = first[(first["sub"] == s) & (first.arm == arm) & (first.region == r)]
                if len(row) != 1:
                    fail("A", f"CSV first-visit row missing {s} {arm} {r}")
                    continue
                n_first += 1
                dmax = max(dmax, abs(float(row.mean_kio.iloc[0]) - med[(s, "ses-01", arm, r)]))
    dmax_r = 0.0
    for s in REPS:
        for ses in ("ses-01", "ses-02"):
            for arm in ARMS:
                for r in REGIONS:
                    row = rep[(rep["sub"] == s) & (rep.ses == ses) & (rep.arm == arm) & (rep.region == r)]
                    if len(row) != 1:
                        fail("A", f"CSV repeat row missing {s} {ses} {arm} {r}")
                        continue
                    n_rep += 1
                    dmax_r = max(dmax_r, abs(float(row.kio.iloc[0]) - med[(s, ses, arm, r)]))
    log(f"  CSV medians: first-visit rows {n_first}/112, max |d| {dmax:.2e}; repeat rows {n_rep}/112, max |d| "
        f"{dmax_r:.2e} (tol 6e-5)")
    if max(dmax, dmax_r) > tol["csv_median_abs"] or n_first != 112 or n_rep != 112:
        fail("A", "CSV median mismatch or incomplete coverage")
    full = {r: {a: [med[(s, "ses-01", a, r)] for s in FIRST] for a in ARMS} for r in REGIONS}
    opp_full = {r: opp_count(full[r]["A1_D19"], full[r]["A2_D49"]) for r in REGIONS}
    csv_opp = opp_count(*[first[(first.region == "cortical_GM") & (first.arm == a)].set_index("sub").loc[FIRST, "mean_kio"]
                          .values for a in ARMS])
    log(f"  opposite pairs (full replay, first visits): {opp_full}; from stored CSV: cortex {csv_opp}")
    if opp_full["cortical_GM"] != 76:
        fail("A", f"cortical opposite count {opp_full['cortical_GM']} != 76")
    prefix_tab = {}
    for n in (256, 1024, 4096):
        a1 = [pref[(s, "ses-01", "A1_D19", n)] for s in FIRST]
        a2 = [pref[(s, "ses-01", "A2_D49", n)] for s in FIRST]
        dm = max(abs(pref[(s, "ses-01", a, n)] - med[(s, "ses-01", a, "cortical_GM")]) for s in FIRST for a in ARMS)
        prefix_tab[n] = dict(opposite=opp_count(a1, a2), max_abs_median_diff=dm,
                             median_abs_median_diff=float(np.median([abs(pref[(s, "ses-01", a, n)] -
                                                                         med[(s, "ses-01", a, "cortical_GM")])
                                                                     for s in FIRST for a in ARMS])))
        log(f"  prefix {n}: opposite {prefix_tab[n]['opposite']}, max |median - full| {dm:.3f}, "
            f"median {prefix_tab[n]['median_abs_median_diff']:.3f}")
    # independent voxel order (grid inferred from the order itself, then the full order recomputed)
    order_ok, grids = True, {}
    for (s, ses), d in ras_order.items():
        hits = infer_grid(d["cortical_GM"])
        if len(hits) != 1:
            order_ok = False
            fail("A", f"order {s} {ses}: grid not uniquely identified ({hits})")
            continue
        ny, nz = hits[0]
        grids[f"{s}_{ses}"] = [int(ny), int(nz)]
        for r, ras in d.items():
            o = strat_order(np.sort(ras), ny, nz)
            if not np.array_equal(np.sort(ras)[o], ras):
                order_ok = False
                fail("A", f"order {s} {ses} {r}: study order != independent stratified radical-inverse order")
    log(f"  voxel order reproduced independently for all 21 scans x 4 regions: {order_ok} (grids {set(map(tuple, grids.values()))})")
    # repeat statistics
    reps = {}
    for r in REGIONS:
        for a in ARMS:
            d = {s: med[(s, "ses-02", a, r)] - med[(s, "ses-01", a, r)] for s in REPS}
            reps[f"{r}|{a}"] = dict(mean_abs=float(np.mean(np.abs(list(d.values())))),
                                    mean_abs_wo_sub002=float(np.mean([abs(v) for k, v in d.items() if k != "sub-002"])),
                                    diffs={k: round(v, 4) for k, v in d.items()})
    log("  repeat |ses2 - ses1| (mean over 7 / 6 without sub-002): " +
        "; ".join(f"{k} {v['mean_abs']:.2f}/{v['mean_abs_wo_sub002']:.2f}" for k, v in reps.items() if "cortical" in k))
    return dict(worst=worst, csv=dict(first_rows=n_first, repeat_rows=n_rep, max_abs_first=dmax, max_abs_repeat=dmax_r,
                                      opposite_from_csv=csv_opp),
                opposite_full=opp_full, prefix=prefix_tab, order_reproduced=order_ok, grids=grids,
                repeat=reps, shell_deviations=shell_dev), med, ras_order


# ============================================================================ 3. Stage A perturbations + attribution

def band_idx(geom_vi, w, off):
    raw = np.floor((geom_vi - (0.40 - off)) / w + 1e-9).astype(int)
    return np.searchsorted(np.unique(raw), raw)


def schemes():
    return [(w, h) for w in (0.02, 0.01, 0.04) for h in (False, True)]


def cf_numpy(lp0, mu0, lp1, mu1, idx):
    """All 8 counterfactuals, independent numpy (log-space band normalization)."""
    nB = idx.max() + 1
    out = np.empty((lp0.shape[0], 8))
    lps, mus = (lp0, lp1), (mu0, mu1)
    lP = [np.stack([logsumexp(lp[:, idx == b], 1) for b in range(nB)], 1) for lp in lps]
    for a in (0, 1):
        for b in (0, 1):
            pi = np.exp(lps[b] - lP[b][:, idx])
            for c in (0, 1):
                inner = np.stack([(pi[:, idx == B] * mus[c][:, idx == B]).sum(1) for B in range(nB)], 1)
                out[:, 4 * a + 2 * b + c] = (np.exp(lP[a]) * inner).sum(1)
    return out


def shapley_perm(f):
    """Shapley values of players (P=4, pi=2, mu=1) by explicit averaging over the 6 orders."""
    phi = np.zeros(3)
    bits = (4, 2, 1)
    for perm in itertools.permutations(range(3)):
        S = 0
        for p in perm:
            phi[p] += f[S | bits[p]] - f[S]
            S |= bits[p]
    return phi / 6


def perturb_folder(folder, stage, med_full, ras_order, cands, attribution, n_check=32, region_set=None):
    """Regional medians per state; independent numpy check of n_check voxels per state; returns dict."""
    out = {}
    rng = np.random.default_rng(7)
    worst = 0.0
    worst_cf = dict(k000=0.0, k111=0.0, cf_numpy=0.0, closure=0.0, geom_numpy=0.0)
    band_ok = True
    for p in sorted((RAW / folder).glob("*.npz")):
        sub, ses, arm = p.stem.split("_", 2)
        z = npz(p)
        states = [str(x) for x in z["states"]]
        means = z["means"]
        # voxel identity: each region's voxels = the first 4096 (or all) of the study order
        for r in (region_set or REGIONS):
            m = z["region"] == RIDX[r]
            if not m.any():
                continue
            ref = ras_order[(sub, ses)][r]
            n = m.sum()
            if folder.endswith(("validate", "fullmask")):
                ok = np.array_equal(z["ras_idx"][m], ref)
            else:
                ok = np.array_equal(z["ras_idx"][m], ref[:min(4096, len(ref))])
            if not ok:
                fail(stage, f"{folder}/{p.stem}: {r} voxels != expected prefix/full set ({n})")
        # independent numpy posterior for n_check voxels per state
        bv = np.array(TRIPLES[arm][1], float)
        sel = rng.choice(len(z["ras_idx"]), min(n_check, len(z["ras_idx"])), replace=False)
        for si, st in enumerate(states):
            mm = apply_iv(st, z["signal"][sel], bv)
            npm = np_post(mm, cands[arm])
            worst = max(worst, float(np.abs(npm[:, 0] - means[sel, si, 0]).max()))
        rec = {}
        for r in (region_set or REGIONS):
            m = z["region"] == RIDX[r]
            if not m.any():
                continue
            rec[r] = {st: float(np.median(means[m, si, 0])) for si, st in enumerate(states)}
        out[(sub, ses, arm)] = dict(medians=rec)
        if attribution and "cf" in z:
            ai = z["attr_pos"]
            cf = z["cf"]
            nv = z["ver_logp"].shape[1]
            gv = z["geom_vi"]
            if not np.allclose(gv, cands[arm].geom_vi, atol=1e-12, rtol=0):
                fail(stage, f"{folder}/{p.stem}: geometry v_i order differs from the independent library build")
            # independent geometry posteriors for verification voxels
            for si, st in enumerate(states):
                lg, mu = np_geom(apply_iv(st, z["signal"][ai[:nv]], bv), cands[arm])
                worst_cf["geom_numpy"] = max(worst_cf["geom_numpy"],
                                             float(np.abs(mu - z["ver_mu"][si]).max()),
                                             float(np.nanmax(np.abs(np.where(np.isfinite(lg), lg - z["ver_logp"][si], 0)))))
            sch_res = []
            for k, (w, h) in enumerate(schemes()):
                idx = band_idx(gv, w, w / 2 if h else 0.0)
                if not np.array_equal(idx, z["band_idx"][k]):
                    band_ok = False
                    fail(stage, f"{folder}/{p.stem}: band assignment scheme {k} differs")
                per_iv = {}
                for j, st in enumerate(states[1:]):
                    c = cf[:, k, j, :]
                    worst_cf["k000"] = max(worst_cf["k000"], float(np.abs(c[:, 0] - means[ai, 0, 0]).max()))
                    worst_cf["k111"] = max(worst_cf["k111"], float(np.abs(c[:, 7] - means[ai, j + 1, 0]).max()))
                    if k in (0, 1) or st.startswith("hiB_add"):
                        mine = cf_numpy(z["ver_logp"][0], z["ver_mu"][0], z["ver_logp"][j + 1], z["ver_mu"][j + 1], idx)
                        worst_cf["cf_numpy"] = max(worst_cf["cf_numpy"], float(np.abs(mine - c[:nv]).max()))
                    f = np.median(c, axis=0)
                    phi = shapley_perm(f)
                    worst_cf["closure"] = max(worst_cf["closure"], abs(phi.sum() - (f[7] - f[0])))
                    vox_phi = np.stack([shapley_perm(row) for row in c[:256]])  # descriptive subset
                    per_iv[st] = dict(total=float(f[7] - f[0]), P=float(phi[0]), pi=float(phi[1]), mu=float(phi[2]),
                                      aggregation=float((f[7] - f[0]) - np.median(c[:, 7] - c[:, 0])),
                                      median_overlap=float(np.median(z["overlap"][:, k, j])),
                                      median_drift=float(np.median(z["drift"][:, k, j])),
                                      vox_phi_median_256=[float(x) for x in np.median(vox_phi, 0)])
                sch_res.append(per_iv)
            out[(sub, ses, arm)]["attr"] = sch_res
            out[(sub, ses, arm)]["ref_occupancy_median"] = [float(x) for x in np.median(z["ref_occupancy"], 0)]
    log(f"  {folder}: {len(out)} jobs; independent numpy posterior max |dk| {worst:.2e}")
    if worst > 1e-8:
        fail(stage, f"{folder}: independent numpy posterior differs by {worst:.2e} > 1e-8")
    if attribution:
        log(f"  {folder} attribution: K000 {worst_cf['k000']:.1e}, K111 {worst_cf['k111']:.1e}, numpy cf "
            f"{worst_cf['cf_numpy']:.1e}, geometry posteriors {worst_cf['geom_numpy']:.1e}, Shapley closure "
            f"{worst_cf['closure']:.1e}; band assignment identical: {band_ok}")
        for k, t in (("k000", 1e-8), ("k111", 1e-8), ("cf_numpy", 1e-8), ("closure", 1e-8), ("geom_numpy", 1e-6)):
            if worst_cf[k] > t:
                fail(stage, f"{folder} attribution {k} {worst_cf[k]:.2e} > {t}")
    return out, dict(numpy=worst, **worst_cf, band_ok=band_ok)


def stage_a_perturb(med_full, ras_order, cands):
    log("\n=== Stage A 3-4. Perturbations (4,096 prefix + attribution), full-mask validation/confirmation")
    pa, chkA = perturb_folder("A/perturb", "A", med_full, ras_order, cands, True, region_set=["cortical_GM"])
    pv, chkV = perturb_folder("A/validate", "A", med_full, ras_order, cands, False, region_set=["cortical_GM"])
    pf, chkF = perturb_folder("A/fullmask", "A", med_full, ras_order, cands, False, region_set=["cortical_GM"])
    full = {**pv, **pf}
    res = {"checks": dict(perturb=chkA, validate=chkV, fullmask=chkF)}
    # reference states equal the replay medians
    dref = max(abs(v["medians"]["cortical_GM"]["reference"] - med_full[(s, ses, a, "cortical_GM")])
               for (s, ses, a), v in full.items())
    res["fullmask_reference_vs_replay_max"] = dref
    log(f"  full-mask reference medians vs replay: max |d| {dref:.2e}")
    if dref > 1e-8:
        fail("A", f"full-mask reference median != replay median ({dref:.2e})")

    def dmed(tab, s, a, st):
        m = tab[(s, "ses-01", a)]["medians"]["cortical_GM"]
        return m[st] - m["reference"]

    def post(tab, s, a, st):
        return tab[(s, "ses-01", a)]["medians"]["cortical_GM"][st]

    # sampling gate
    samp_med = max(abs(post(pa, s, a, "reference") - med_full[(s, "ses-01", a, "cortical_GM")]) for s in FIRST for a in ARMS)
    samp_opp = opp_count(*[[post(pa, s, a, "reference") for s in FIRST] for a in ARMS])
    res["sampling"] = dict(max_abs_median_diff=samp_med, prefix_opposite=samp_opp, full_opposite=76,
                           fail=bool(samp_med > 1.0 or abs(samp_opp - 76) > 5))
    log(f"  sampling: max |median_4096 - full| {samp_med:.3f} (<= 1.0); prefix opposite {samp_opp} vs full 76 (<= 5)")
    # per-intervention changes, opposite counts
    tab = {}
    for st in IV_A:
        d_pref = {a: [dmed(pa, s, a, st) for s in FIRST] for a in ARMS}
        opp_pref = opp_count(*[[post(pa, s, a, st) for s in FIRST] for a in ARMS])
        row = dict(delta_prefix=d_pref, opposite_prefix=opp_pref)
        if st.startswith("hiB_add"):
            row["delta_full"] = {a: [dmed(full, s, a, st) for s in FIRST] for a in ARMS}
            row["opposite_full"] = opp_count(*[[post(full, s, a, st) for s in FIRST] for a in ARMS])
        else:
            vs = CFG["sampling"]["validation_subjects"]
            row["delta_full_validation"] = {a: {s: dmed(full, s, a, st) for s in vs} for a in ARMS}
        tab[st] = row
        log(f"  {st:20s} median dA1 {np.median(d_pref['A1_D19']):+.3f} dA2 {np.median(d_pref['A2_D49']):+.3f} (prefix); "
            f"opposite prefix {opp_pref}" + (f", full {row['opposite_full']}; full median dA1 "
                                             f"{np.median(row['delta_full']['A1_D19']):+.3f} dA2 "
                                             f"{np.median(row['delta_full']['A2_D49']):+.3f}" if 'opposite_full' in row else ""))
    res["interventions"] = tab
    # full-mask validation gate
    diffs = []
    for (s, ses, a), v in full.items():
        for st in v["medians"]["cortical_GM"]:
            if st == "reference":
                continue
            diffs.append(abs(dmed(pa, s, a, st) - dmed(full, s, a, st)))
    sign_rows = {}
    for st in ("hiB_add+0.001", "hiB_add-0.001"):
        for a in ARMS:
            want = (1 if a == "A1_D19" else -1) * (1 if st.endswith("+0.001") else -1)
            dp, dfu = np.array(tab[st]["delta_prefix"][a]), np.array(tab[st]["delta_full"][a])
            sign_rows[f"{st}|{a}"] = dict(proxy_sign_prefix=int((np.sign(dp) == want).sum()),
                                          proxy_sign_full=int((np.sign(dfu) == want).sum()),
                                          n_sign_flips=int((np.sign(dp) != np.sign(dfu)).sum()))
    vfail = []
    if np.median(diffs) > 0.10:
        vfail.append(f"median |dprefix - dfull| {np.median(diffs):.3f} > 0.10")
    for k, v in sign_rows.items():
        if abs(v["proxy_sign_prefix"] - v["proxy_sign_full"]) > 1 or v["n_sign_flips"] > 1:
            vfail.append(f"{k}: proxy-sign prefix {v['proxy_sign_prefix']} vs full {v['proxy_sign_full']}, flips {v['n_sign_flips']}")
    for st in ("hiB_add+0.001", "hiB_add-0.001"):
        if abs(tab[st]["opposite_prefix"] - tab[st]["opposite_full"]) > 5:
            vfail.append(f"{st}: opposite prefix {tab[st]['opposite_prefix']} vs full {tab[st]['opposite_full']}")
    res["validation"] = dict(n_comparisons=len(diffs), median_abs_diff=float(np.median(diffs)),
                             max_abs_diff=float(np.max(diffs)), sign_rows=sign_rows, failures=vfail, fail=bool(vfail))
    log(f"  full-mask validation: {len(diffs)} comparisons, median |dprefix - dfull| {np.median(diffs):.4f} "
        f"(max {np.max(diffs):.3f}); sign rows {sign_rows}; failures {vfail}")
    # STOP-S
    stops = {st: (tab[st]["opposite_full"] if st.startswith("hiB_add") else tab[st]["opposite_prefix"]) for st in IV_A}
    res["stop_s_counts"] = stops
    res["stop_s"] = bool(min(stops.values()) <= 45)
    log(f"  STOP-S counts (full for hiB_add, prefix otherwise): {stops} -> {'STOP-S' if res['stop_s'] else 'no redirect'}")
    # mechanism
    m1 = {}
    for st in ("hiB_add+0.001", "hiB_add-0.001"):
        sgn = 1 if st.endswith("+0.001") else -1
        m1[st] = dict(A1=int((np.array(tab[st]["delta_full"]["A1_D19"]) * sgn > 0).sum()),
                      A2=int((np.array(tab[st]["delta_full"]["A2_D49"]) * sgn < 0).sum()))
    M1 = all(v["A1"] >= 12 and v["A2"] >= 12 for v in m1.values())
    m2 = []
    m3 = {}
    for k in range(6):
        ok_all = True
        cnts = {}
        for st in ("hiB_add+0.001", "hiB_add-0.001"):
            for a in ARMS:
                n = 0
                for s in FIRST:
                    r = pa[(s, "ses-01", a)]["attr"][k][st]
                    geo = r["P"] + r["pi"]
                    if np.sign(geo) == np.sign(r["total"]) and abs(r["mu"]) < abs(geo):
                        n += 1
                cnts[f"{st}|{a}"] = n
                ok_all &= n >= 12
        m2.append(dict(scheme=f"w{schemes()[k][0]:g}_{'half' if schemes()[k][1] else 'zero'}", pass_=bool(ok_all), counts=cnts))
    for st in ("hiB_add+0.001", "hiB_add-0.001"):
        for a in ARMS:
            m3[f"{st}|{a}"] = int(sum(len({np.sign(pa[(s, 'ses-01', a)]['attr'][k][st]['P']) for k in range(6)}) == 1
                                      for s in FIRST))
    M2 = sum(x["pass_"] for x in m2) >= 5
    mech = "SURVIVES" if (M1 and M2) else ("SIGN_ONLY" if M1 else "FAILS")
    res["mechanism"] = dict(M1=M1, M1_counts=m1, M2=M2, M2_schemes=m2, M3_stable_scans=m3, classification=mech)
    log(f"  M1 {M1} {m1}")
    for x in m2:
        log(f"  M2 {x['scheme']}: pass {x['pass_']} {x['counts']}")
    log(f"  M3 between-band sign stable across 6 schemes (scans of 14): {m3}")
    log(f"  mechanism classification: {mech}")
    # attribution summary (primary scheme, median over scans)
    summ = {}
    for st in IV_A:
        for a in ARMS:
            rows = [pa[(s, "ses-01", a)]["attr"][0][st] for s in FIRST]
            summ[f"{st}|{a}"] = {k: float(np.median([r[k] for r in rows])) for k in ("total", "P", "pi", "mu", "aggregation",
                                                                                    "median_overlap", "median_drift")}
    res["attribution_primary_medians"] = summ
    for k, v in summ.items():
        log(f"  attr w0.02 {k}: total {v['total']:+.3f} P {v['P']:+.3f} pi {v['pi']:+.3f} mu {v['mu']:+.3f} "
            f"aggregation {v['aggregation']:+.3f} overlap {v['median_overlap']:.3f}")
    res["ref_occupancy_median"] = float(np.median([pa[(s, "ses-01", a)]["ref_occupancy_median"][0] for s in FIRST for a in ARMS]))
    return res, pa, full


# ============================================================================ 4. RDR §2 table and early controls

def rdr2_section(cands0):
    log("\n=== Stage A 5. RDR §2 table reproduction (independent, original library, noiseless, V0)")
    z = npz(RAW / "A/controls/controlsA.npz")
    res, ok = {}, True
    for arm in ARMS:
        c = cands0[arm]
        for lo, hi in CFG["controls"]["rdr2_steps"]:
            K = []
            for rate in (lo, hi):
                gk = c.kgrid
                j = np.argmax(gk == rate, axis=1)
                assert np.all(gk[np.arange(c.G), j] == rate)
                Lg = c.L[c.order].reshape(c.G, c.nk, -1)
                m = Lg[np.arange(c.G), j]
                K.append(np.concatenate([np_post(m[i:i + 64], c)[:, 0] for i in range(0, c.G, 64)]))
            step = K[1] - K[0]
            key = f"{lo}-{hi}"
            mine = [int((step > 0).sum()), round(float(np.median(step)), 2)]
            exp = CFG["controls"]["rdr2_expected"][arm][key]
            studyd = float(np.abs(step - z[f"{arm}_rdr2_{key}"]).max())
            res[f"{arm}|{key}"] = dict(independent=mine, expected=exp, max_abs_vs_study=studyd)
            if mine[0] != exp[0] or abs(mine[1] - exp[1]) > 1e-9:
                ok = False
                fail("A", f"RDR2 {arm} {key}: {mine} != {exp}")
        log(f"  {arm}: " + "; ".join(f"{k.split('|')[1]} {v['independent']} (RDR {v['expected']})"
                                      for k, v in res.items() if k.startswith(arm)) +
            f"; geometries {cands0[arm].G}")
    res["match"] = ok
    return res


# ============================================================================ 5. projected Stage B time

def timing_section():
    log("\n=== Stage A gate: projected Stage B wall time and actual run times")

    def rows(folder):
        out = []
        for js in sorted((RAW / folder).glob("*.json")):
            m = jload(js)
            out.append((m.get("wall_s", 0.0), m.get("n_vox", 0), len(m.get("states", [])) or 1))
        return out
    tA = {f: sum(r[0] for r in rows(f"A/{f}")) for f in ("noise", "replay", "perturb", "validate", "fullmask", "controls")}
    tB = {f: sum(r[0] for r in rows(f"B/{f}")) for f in ("perturb_cortex", "perturb_controls", "perturb_repeat", "step3",
                                                          "variants", "controls", "erosion")}
    attr = sum(r[0] for r in rows("A/perturb")) / sum(r[1] * r[2] for r in rows("A/perturb"))
    plain = sum(r[0] for r in rows("A/fullmask")) / sum(r[1] * r[2] for r in rows("A/fullmask"))
    # B projection from Stage A rates (auditor's own model; voxel counts from the replay prefix sizes)
    n_ctrl = n_rep = n_s3 = 0
    for s in FIRST:
        z = npz(RAW / "A/replay" / f"{s}_ses-01_A1_D19.npz", ["region"])
        n_ctrl += sum(min(4096, int((z["region"] == RIDX[r]).sum())) for r in REGIONS[1:])
        n_s3 += sum(min(4096, int((z["region"] == RIDX[r]).sum())) for r in REGIONS)
    for s in REPS:
        z = npz(RAW / "A/replay" / f"{s}_ses-02_A1_D19.npz", ["region"])
        n_rep += sum(min(4096, int((z["region"] == RIDX[r]).sum())) for r in REGIONS)
    proj = dict(perturb_cortex=28 * 4096 * 11 * attr, perturb_controls=2 * n_ctrl * 17 * plain,
                perturb_repeat=2 * n_rep * 17 * plain, step3=3 * n_s3 * attr,
                variants=tA["perturb"] / 28 * 42 * (96 / 87), controls=35 * 60, erosion=120)
    total_proj = sum(proj.values())
    res = dict(stage_A_job_seconds=tA, stage_A_total_h=sum(tA.values()) / 3600, attr_rate_s=attr, plain_rate_s=plain,
               projection_s=proj, projected_B_h=total_proj / 3600, stage_B_job_seconds=tB,
               stage_B_total_h=sum(tB.values()) / 3600)
    log(f"  Stage A job time {res['stage_A_total_h']:.2f} h (cap 4.5); rates attr {attr*1e3:.2f} ms, plain {plain*1e3:.3f} ms "
        f"per voxel-state; auditor projection of Stage B {res['projected_B_h']:.2f} h (cap 8; variants/controls/erosion "
        f"terms use the prereg's per-job estimates scaled by the measured perturb rate)")
    log(f"  actual Stage B job time {res['stage_B_total_h']:.2f} h: " + ", ".join(f"{k} {v/60:.0f} min" for k, v in tB.items()))
    return res


# ============================================================================ 6. Stage B perturbations

def stage_b_perturb(med_full, ras_order, cands, pa):
    log("\n=== Stage B 1. Perturbations: cortex (extra interventions), control regions, repeats")
    pc, chkC = perturb_folder("B/perturb_cortex", "B", med_full, ras_order, cands, True, n_check=16, region_set=["cortical_GM"])
    pk, chkK = perturb_folder("B/perturb_controls", "B", med_full, ras_order, cands, False, n_check=16, region_set=REGIONS[1:])
    pr, chkR = perturb_folder("B/perturb_repeat", "B", med_full, ras_order, cands, False, n_check=16)
    res = dict(checks=dict(cortex=chkC, controls=chkK, repeat=chkR))
    # cortex reference identical to Stage A perturb reference
    dref = max(abs(pc[k]["medians"]["cortical_GM"]["reference"] - pa[k]["medians"]["cortical_GM"]["reference"]) for k in pc)
    res["cortex_reference_vs_stageA"] = dref
    if dref > 1e-10:
        fail("B", f"perturb_cortex reference != Stage A perturb reference ({dref:.2e})")
    cort = {}
    for st in IV_B:
        d = {a: [pc[(s, "ses-01", a)]["medians"]["cortical_GM"][st] - pc[(s, "ses-01", a)]["medians"]["cortical_GM"]["reference"]
                 for s in FIRST] for a in ARMS}
        o = opp_count(*[[pc[(s, "ses-01", a)]["medians"]["cortical_GM"][st] for s in FIRST] for a in ARMS])
        attr = {a: {k: float(np.median([pc[(s, "ses-01", a)]["attr"][0][st][k] for s in FIRST])) for k in ("total", "P", "pi", "mu")}
                for a in ARMS}
        cort[st] = dict(median_delta={a: float(np.median(v)) for a, v in d.items()}, opposite_prefix=o, attribution_w002=attr,
                        n_A1_up=int((np.array(d["A1_D19"]) > 0).sum()), n_A2_up=int((np.array(d["A2_D49"]) > 0).sum()))
        log(f"  cortex {st:16s} median dA1 {np.median(d['A1_D19']):+.3f} dA2 {np.median(d['A2_D49']):+.3f}; opposite {o}")
    res["cortex"] = cort
    ctrl = {}
    for r in REGIONS[1:]:
        ref_opp = opp_count(*[[pk[(s, "ses-01", a)]["medians"][r]["reference"] for s in FIRST] for a in ARMS])
        rows = {}
        for st in IV_A + IV_B:
            d = {a: [pk[(s, "ses-01", a)]["medians"][r][st] - pk[(s, "ses-01", a)]["medians"][r]["reference"] for s in FIRST]
                 for a in ARMS}
            rows[st] = dict(median_delta={a: float(np.median(v)) for a, v in d.items()},
                            opposite=opp_count(*[[pk[(s, "ses-01", a)]["medians"][r][st] for s in FIRST] for a in ARMS]))
        ctrl[r] = dict(reference_opposite_prefix=ref_opp, rows=rows)
        log(f"  {r}: reference opposite (prefix) {ref_opp}; hiB_add+ dA1 {rows['hiB_add+0.001']['median_delta']['A1_D19']:+.3f} "
            f"dA2 {rows['hiB_add+0.001']['median_delta']['A2_D49']:+.3f}; min opposite over 16 ivs "
            f"{min(v['opposite'] for v in rows.values())}")
    res["controls"] = ctrl
    repm = {}
    for r in REGIONS:
        rows = {}
        for st in IV_A + IV_B:
            rows[st] = {a: float(np.median([pr[(s, "ses-02", a)]["medians"][r][st] - pr[(s, "ses-02", a)]["medians"][r]["reference"]
                                            for s in REPS])) for a in ARMS}
        repm[r] = rows
        log(f"  repeats {r}: hiB_add+ median dA1 {rows['hiB_add+0.001']['A1_D19']:+.3f} dA2 {rows['hiB_add+0.001']['A2_D49']:+.3f}")
    res["repeats"] = repm
    return res


# ============================================================================ 7. Step 3 cross-arm reference

def step3_section(pa):
    log("\n=== Stage B 2. Step 3 cross-arm reference attribution (cortex; controls descriptive)")
    sch = [f"w{w:g}_{'half' if h else 'zero'}" for w, h in schemes()]
    cut, treat = CFG["step3"]["support_cutoffs"], CFG["step3"]["unsupported_treatments"]
    data = {}
    res = {"combos": {}, "a8": {}, "a8_band": {}, "priorfrozen": {}}
    for s in FIRST:
        with np.load(RAW / "B/step3" / f"{s}_ses-01.npz") as zz:
            z = {k: zz[k] for k in zz.files if not k.endswith("_V")}
        data[s] = z
        # consistency with Stage A perturb reference (cortex)
        c = z["region"] == 0
        for a in ARMS:
            ref = pa[(s, "ses-01", a)]["medians"]["cortical_GM"]["reference"]
            if abs(np.median(z[f"{a}_means"][c, 0]) - ref) > 1e-8:
                fail("B", f"step3 {s} {a}: cortical median != Stage A perturb reference")
    for r in REGIONS:
        ri = RIDX[r]
        for si, sname in enumerate(sch):
            P, M = {}, {}
            S1, S0 = {}, {}
            for s in FIRST:
                z = data[s]
                m = z["region"] == ri
                for a in ARMS:
                    lP = z[f"{a}_{sname}_logP"][m].astype(float)
                    p = np.exp(lP)
                    mm = np.nan_to_num(z[f"{a}_{sname}_M"][m].astype(float), nan=0.0)
                    P[(s, a)], M[(s, a)] = p, mm
                    S1[(s, a)] = (p * mm).mean(0)
                    S0[(s, a)] = p.mean(0)
            for ci, cu in enumerate(cut):
                for tr in treat:
                    n_opp, unsup = 0, []
                    for i, j in itertools.combinations(range(14), 2):
                        keep = [FIRST[x] for x in range(14) if x not in (i, j)]
                        num = sum(S1[(s, a)] for s in keep for a in ARMS)
                        den = sum(S0[(s, a)] for s in keep for a in ARMS)
                        share = den / (2 * len(keep))
                        Mref = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
                        sup = share >= cu
                        sc = {}
                        for x in (i, j):
                            for a in ARMS:
                                p, mm = P[(FIRST[x], a)], M[(FIRST[x], a)]
                                um = p[:, ~sup].sum(1)
                                if r == "cortical_GM":
                                    unsup.append(um)
                                if tr == "retain_own":
                                    K = (p[:, sup] * Mref[sup]).sum(1) + (p[:, ~sup] * mm[:, ~sup]).sum(1)
                                else:
                                    K = (p[:, sup] * Mref[sup]).sum(1) / np.maximum(p[:, sup].sum(1), 1e-300)
                                sc[(x, a)] = np.median(K)
                        if (sc[(i, "A1_D19")] - sc[(j, "A1_D19")]) * (sc[(i, "A2_D49")] - sc[(j, "A2_D49")]) < 0:
                            n_opp += 1
                    key = f"{r}|{sname}|{cu:g}|{tr}"
                    res["combos"][key] = dict(opposite=n_opp,
                                              median_unsupported=float(np.median(np.concatenate(unsup))) if unsup else None)
            # A8 band-level analogue
            if r == "cortical_GM" or True:
                sc = {a: [] for a in ARMS}
                for s in FIRST:
                    z = data[s]
                    m = z["region"] == ri
                    p8 = np.exp(z[f"A8_all_{sname}_logP"][m].astype(float))
                    for a in ARMS:
                        mm = np.nan_to_num(z[f"{a}_{sname}_M"][m].astype(float), nan=0.0)
                        sc[a].append(np.median((p8 * mm).sum(1)))
                res["a8_band"][f"{r}|{sname}"] = opp_count(sc["A1_D19"], sc["A2_D49"])
        sc = {a: [np.median(data[s][f"a8weights_{a}"][data[s]["region"] == ri]) for s in FIRST] for a in ARMS}
        res["a8"][r] = opp_count(sc["A1_D19"], sc["A2_D49"])
        sc = {a: [np.median(data[s][f"priorfrozen_{a}"][data[s]["region"] == ri]) for s in FIRST] for a in ARMS}
        res["priorfrozen"][r] = opp_count(sc["A1_D19"], sc["A2_D49"])
        own = {a: [np.median(data[s][f"{a}_means"][data[s]["region"] == ri, 0]) for s in FIRST] for a in ARMS}
        res.setdefault("own_opposite", {})[r] = opp_count(own["A1_D19"], own["A2_D49"])
        cc = [v["opposite"] for k, v in res["combos"].items() if k.startswith(r + "|")]
        if r == "cortical_GM":
            cc2 = [v["opposite"] for k, v in res["combos"].items() if k.startswith(r + "|") and k.split("|")[2] != "0.05"]
            res["cortex_range_without_cutoff_0.05"] = [min(cc2), max(cc2)]
        log(f"  {r}: own {res['own_opposite'][r]}; cross-arm-reference opposite range {min(cc)}-{max(cc)} over {len(cc)} combos; "
            f"A8-weight {res['a8'][r]}; A8 band-level {[res['a8_band'][f'{r}|{x}'] for x in sch]}; prior-frozen {res['priorfrozen'][r]}")
    # qg sanity: prior geometry marginal identical in all jobs and sums to 1
    qg = [data[s]["prior_geometry_marginal"] for s in FIRST]
    res["prior_marginal_identical"] = bool(all(np.array_equal(qg[0], q) for q in qg)) and abs(qg[0].sum() - 1) < 1e-12
    cc = [v["opposite"] for k, v in res["combos"].items() if k.startswith("cortical_GM|")]
    prim = res["combos"]["cortical_GM|w0.02_zero|0.01|retain_own"]
    res["cortex_range"] = [min(cc), max(cc)]
    res["primary"] = prim
    res["unstable"] = bool(max(cc) - min(cc) > 15 or prim["median_unsupported"] > 0.10)
    for k, v in res["combos"].items():
        if k.startswith("cortical_GM"):
            log(f"    {k}: opposite {v['opposite']}" + (f", median unsupported {v['median_unsupported']:.4f}"
                                                           if v["median_unsupported"] is not None else ""))
    log(f"  cortex cross-arm range {min(cc)}-{max(cc)} (span {max(cc)-min(cc)}, unstable if > 15); primary opposite "
        f"{prim['opposite']}, median unsupported mass {prim['median_unsupported']:.4f} (unstable if > 0.10) -> "
        f"{'UNSTABLE' if res['unstable'] else 'stable'}")
    return res


# ============================================================================ 8. variants

def v1_numpy(m, c, cal, sigma_d, s0):
    nd = np.array([cal["n_dir"][str(b)] for b in c.bvals], float)
    out = []
    for v in range(len(m)):
        x = m[v]
        S = np.diag((cal["sigma_abs"] / s0[v]) ** 2 / nd + sigma_d ** 2) + cal["sigma_temp"] ** 2 / cal["n_b0"] * np.outer(x, x)
        A = np.linalg.inv(S)
        d = x[None, :] - c.L
        lw = np.log(c.q) - 0.5 * np.einsum("ci,ij,cj->c", d, A, d)
        lw -= lw.max()
        w = np.exp(lw)
        out.append((w / w.sum()) @ c.k)
    return np.array(out)


def rice_mean(nu, s):
    from scipy.special import i0e, i1e
    t = nu ** 2 / (4 * s ** 2)
    return s * np.sqrt(np.pi / 2) * ((1 + 2 * t) * i0e(t) + 2 * t * i1e(t))


def variants_section(cands, pa, jensen_class1, skip_v23):
    log("\n=== Stage B 3. Step 4 variants on human data (cortex, 4,096 prefix)")
    import csv as _csv
    sig = {(r["sub"], r["ses"], r["part"]): r for r in _csv.DictReader(SIGMA_CSV.open(encoding="utf-8-sig"))}
    names1 = CFG["variants"]["class1"]
    names2 = CFG["variants"]["class2"]
    med = {}
    chk = dict(v0_vs_perturb=0.0, v1_numpy=0.0, v4_numpy_binned=0.0, v4_numpy_exact=0.0, v23=0.0,
               sigma_d=0.0, a_bounds=0.0)
    nonf = {}
    v4cause = {}
    rng = np.random.default_rng(11)
    for s, ses in ALL:
        for arm in ARMS:
            p = RAW / "B/variants" / f"{s}_{ses}_{arm}"
            z = npz(p.with_suffix(".npz"))
            meta = jload(p.with_suffix(".json"))
            cal = meta["calibration"]
            # voxel identity = cortical 4,096 prefix
            a1 = npz(RAW / "A/replay" / f"{s}_{ses}_A1_D19.npz", ["ras_idx", "region"])
            if not np.array_equal(z["ras_idx"], a1["ras_idx"][a1["region"] == 0][:4096]):
                fail("B", f"variants {s} {ses} {arm}: voxels != cortical 4,096 prefix")
            # calibration recomputation (sigma_d from sigma_summary rms_GM and the noise record)
            nz = npz(RAW / "A/noise" / f"{s}_{ses}.npz", ["sigma_abs", "s0_cortex_median"])
            rms = float(sig[(s, ses, "real")]["median_rms_GM"])
            th = float(nz["sigma_abs"]) / float(nz["s0_cortex_median"])
            sd = np.sqrt(max(rms ** 2 - th ** 2 * np.mean(1 / np.array([32, 64, 64, 64, 64, 32, 64, 64, 64.])), 0))
            chk["sigma_d"] = max(chk["sigma_d"], abs(sd - cal["sigma_d"]))
            ab = (1 - 3 * cal["sigma_temp_q75"] / np.sqrt(cal["n_b0"]), 1 + 3 * cal["sigma_temp_q75"] / np.sqrt(cal["n_b0"]))
            chk["a_bounds"] = max(chk["a_bounds"], float(np.abs(np.array(ab) - np.array(meta["a_bounds"])).max()))
            if ses == "ses-01":
                v0 = pa[(s, ses, arm)]["medians"]["cortical_GM"]["reference"]
                chk["v0_vs_perturb"] = max(chk["v0_vs_perturb"], abs(np.median(z["V0_baseline"][:, 0]) - v0))
            for n in names1 + names2:
                if n in z:
                    k = z[n][:, 0]
                    bad = int((~np.isfinite(z[n])).sum())
                    if bad:
                        nonf[f"{s}_{ses}_{arm}|{n}"] = bad
                    med[(s, ses, arm, n)] = float(np.nanmedian(k)) if bad else float(np.median(k))
            # independent V1 on 8 voxels
            c = cands[arm]
            c.bvals = TRIPLES[arm][1]
            sel = rng.choice(4096, 8, replace=False)
            v1 = v1_numpy(z["signal"][sel], c, dict(cal, n_dir=meta["calibration"]["n_dir"]), cal["sigma_d"], z["s0"][sel])
            chk["v1_numpy"] = max(chk["v1_numpy"], float(np.abs(v1 - z["V1_thermal_disc"][sel, 0]).max()))
            if "V4_magnitude_rician" in z:
                badrows = ~np.isfinite(z["V4_magnitude_rician"]).all(1)
                if badrows.any():
                    v4cause[f"{s}_{ses}_{arm}"] = dict(nonfinite_rows=int(badrows.sum()),
                                                       s0_mag_le0=int((z["s0_mag"] <= 0).sum()),
                                                       rows_equal=bool(np.array_equal(badrows, z["s0_mag"] <= 0)))
                calm = meta["calibration_mag"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    sv = calm["sigma_abs"] / z["s0_mag"]
                    lo = np.log(sv)
                    b = np.floor((lo - lo[np.isfinite(lo)].min()) / np.log1p(0.02))
                fin = np.flatnonzero(np.isfinite(z["V4_magnitude_rician"][:, 0]))
                sel4 = rng.choice(fin, min(8, len(fin)), replace=False) if len(fin) else np.array([], int)
                for v in sel4:
                    centre = np.exp(lo[np.isfinite(lo)].min() + (b[v] + 0.5) * np.log1p(0.02))
                    kb = np_post(z["signal_mag"][v][None], c, L=rice_mean(c.L, centre))[0, 0]
                    ke = np_post(z["signal_mag"][v][None], c, L=rice_mean(c.L, sv[v]))[0, 0]
                    chk["v4_numpy_binned"] = max(chk["v4_numpy_binned"], abs(kb - z["V4_magnitude_rician"][v, 0]))
                    chk["v4_numpy_exact"] = max(chk["v4_numpy_exact"], abs(ke - z["V4_magnitude_rician"][v, 0]))
            if not skip_v23 and (s, ses) in (("sub-001", "ses-01"), ("sub-009", "ses-01")):
                sys.path.insert(0, str(REPO))
                from madi.fitters import bayes_fit
                from madi.library import load_library_meta
                meta_l = load_library_meta(str(LIB))
                sel2 = rng.choice(4096, 4, replace=False)
                Lc = (c.L, c.k, c.rho, c.V, c.q)
                for n, kw in (("V2_bounded_baseline", dict(s0_posterior="fixed_sigma", a_bounds=tuple(meta["a_bounds"]))),
                              ("V3_bretthorst", dict(s0_posterior="bretthorst"))):
                    m = z["signal"][sel2]
                    o = bayes_fit(m, None, sigma_m=SIGMA_M, lib_delta_pairs=meta_l["delta_pairs"], lib_b_values=meta_l["b_values"],
                                  n_b=meta_l["n_b"], fit_triples=[tuple(t) for t in meta["fit_triples"]], fit_s0=True, raw_signal=m,
                                  s0_ref=np.ones(len(m)), use_gpu=False, voxel_chunk=256, candidates=Lc, **kw)
                    chk["v23"] = max(chk["v23"], float(np.abs(np.asarray(o["kio_mean"]) - z[n][sel2, 0]).max()))
    log(f"  checks: V0 == perturb reference {chk['v0_vs_perturb']:.1e}; V1 numpy {chk['v1_numpy']:.1e}; V4 numpy (binned) "
        f"{chk['v4_numpy_binned']:.1e}, V4 exact-sigma vs binned {chk['v4_numpy_exact']:.2e}; V2/V3 bayes_fit reproduction "
        f"{chk['v23']:.1e}; sigma_d recomputed {chk['sigma_d']:.1e}; a_bounds {chk['a_bounds']:.1e}")
    if chk["v0_vs_perturb"] > 1e-8 or chk["v1_numpy"] > 1e-6 or chk["v4_numpy_binned"] > 1e-6 or chk["sigma_d"] > 1e-9:
        fail("B", f"variant recomputation mismatch {chk}")
    if nonf:
        log(f"  non-finite variant outputs: {nonf}")
    log(f"  V4 non-finite rows vs magnitude S0 <= 0: {v4cause}")
    res = dict(checks=chk, nonfinite=nonf, v4_nonfinite_cause=v4cause, rows={})
    for n in names1 + names2:
        if (FIRST[0], "ses-01", "A1_D19", n) not in med:
            continue
        a1 = [med[(s, "ses-01", "A1_D19", n)] for s in FIRST]
        a2 = [med[(s, "ses-01", "A2_D49", n)] for s in FIRST]
        row = dict(opposite=opp_count(a1, a2), lopo=lopo(a1, a2), median_A1=float(np.median(a1)),
                   median_A2=float(np.median(a2)), nonfinite_jobs=sorted(k.split("|")[0] for k in nonf if k.endswith("|" + n)))
        if (REPS[0], "ses-02", "A1_D19", n) in med:
            row["repeat_mean_abs"] = {a: float(np.mean([abs(med[(s, "ses-02", a, n)] - med[(s, "ses-01", a, n)]) for s in REPS]))
                                      for a in ARMS}
            row["repeat_opposite_ses02"] = opp_count([med[(s, "ses-02", "A1_D19", n)] for s in REPS],
                                                     [med[(s, "ses-02", "A2_D49", n)] for s in REPS])
        res["rows"][n] = row
        log(f"  {n:30s} opposite {row['opposite']:3d}/91 LOPO {row['lopo']}; median A1 {row['median_A1']:.2f} A2 {row['median_A2']:.2f}"
            + (f"; non-finite in {row['nonfinite_jobs']}" if row["nonfinite_jobs"] else ""))
    # baseline SNR association (Class 2)
    from scipy.stats import spearmanr
    snr, dif = [], []
    for s in FIRST:
        nz = npz(RAW / "A/noise" / f"{s}_ses-01.npz", ["sigma_abs", "s0_cortex_median"])
        snr.append(float(nz["s0_cortex_median"]) / float(nz["sigma_abs"]))
        dif.append(med[(s, "ses-01", "A1_D19", "V0_baseline")] - med[(s, "ses-01", "A2_D49", "V0_baseline")])
    rho, pval = spearmanr(snr, dif)
    res["snr_association"] = dict(spearman=float(rho), p=float(pval), snr=snr, a1_minus_a2=dif)
    log(f"  Class 2 baseline SNR vs A1-A2 cortical (prefix V0): Spearman {rho:+.3f} (p {pval:.3f})")
    return res


# ============================================================================ 9. synthetic controls

def control_metrics(K, gvi, margin, rng, n_regions=400, n_vox=1024):
    """Region-level metrics for K (G, 3 rates [60,65,70], R)."""
    G, _, R = K.shape

    def region(rate_i, pool):
        g = rng.choice(pool, n_vox)
        r = rng.integers(0, R, n_vox)
        return g, np.median(K[g, rate_i, r])

    allg = np.arange(G)
    lowg = np.flatnonzero(gvi < np.median(gvi))
    highg = np.flatnonzero(gvi >= np.median(gvi))
    up, dn, rnd, geo, h1, h2 = [], [], [], [], [], []
    for _ in range(n_regions):
        g = rng.choice(G, n_vox)
        up.append(np.median(K[g, 2, rng.integers(0, R, n_vox)]) - np.median(K[g, 0, rng.integers(0, R, n_vox)]))
        g = rng.choice(G, n_vox)
        dn.append(np.median(K[g, 0, rng.integers(0, R, n_vox)]) - np.median(K[g, 2, rng.integers(0, R, n_vox)]))
        c = rng.integers(0, 3)
        rnd.append(abs(region(c, allg)[1] - region(c, allg)[1]))
        c = rng.integers(0, 3)
        geo.append(abs(region(c, lowg)[1] - region(c, highg)[1]))
        g = rng.choice(G, n_vox)
        h1.append(np.median(K[g, 1, rng.integers(0, R, n_vox)]) - np.median(K[g, 0, rng.integers(0, R, n_vox)]))
        h2.append(np.median(K[g, 2, rng.integers(0, R, n_vox)]) - np.median(K[g, 1, rng.integers(0, R, n_vox)]))
    up, dn = np.array(up), np.array(dn)
    return dict(recovery=float(((up > 0).mean() + (dn < 0).mean()) / 2), up_correct=float((up > 0).mean()),
                down_correct=float((dn < 0).mean()), slope=float(np.median(np.r_[up, -dn]) / 10),
                false_random=float((np.array(rnd) > margin).mean()), false_geometry=float((np.array(geo) > margin).mean()),
                half_60_65=dict(correct=float((np.array(h1) > 0).mean()), median=float(np.median(h1))),
                half_65_70=dict(correct=float((np.array(h2) > 0).mean()), median=float(np.median(h2))),
                voxel_correct_sign=float((K[:, 2, :] > K[:, 0, :]).mean()),
                voxel_median_step=float(np.median(K[:, 2, :] - K[:, 0, :])))


def controls_section(jensen_class1, var_rows):
    log("\n=== Stage B 4. Synthetic dictionary controls (auditor's own region draws, seed 20261214)")
    za = npz(RAW / "A/controls/controlsA.npz")
    zb = npz(RAW / "B/controls/controlsB.npz")
    Z = {**za, **zb}
    res = {"metrics": {}, "csf": {}}
    for arm in ARMS:
        gvi = Z[f"{arm}_geom_vi"]
        for n in ["V0_baseline", "V0_baseline@temporal"] + [x for x in CFG["variants"]["class1"] + CFG["variants"]["class2"]
                                                              if x != "V0_baseline"]:
            key = f"{arm}_{n}"
            if key not in Z:
                log(f"[MISSING] control array {key}")
                continue
            K = Z[key]
            bad = int((~np.isfinite(K)).sum())
            rng = np.random.default_rng(CFG["controls"]["seed"])
            if bad:
                Kc = K.copy()
                # non-finite rows: excluded (geometry dropped) so the metric is defined; recorded
                okg = np.isfinite(K).all(axis=(1, 2))
                Kc = K[okg]
                m = control_metrics(Kc, gvi[okg], MARGIN[arm], rng)
                m["nonfinite_values"] = bad
                m["geometries_dropped"] = int((~okg).sum())
            else:
                m = control_metrics(K, gvi, MARGIN[arm], rng)
            res["metrics"][f"{arm}|{n}"] = m
            log(f"  {arm} {n:32s} recovery {m['recovery']:.3f} slope {m['slope']:.3f} false random {m['false_random']:.3f} "
                f"geometry {m['false_geometry']:.3f}" + (f" [non-finite {bad}, geometries dropped {m['geometries_dropped']}]" if bad else ""))
        for f in CFG["controls"]["csf_fractions"]:
            K = Z[f"{arm}_csf{f:g}"]
            K0 = Z[f"{arm}_csf0"]
            rng = np.random.default_rng(CFG["controls"]["seed"])
            m = control_metrics(K, gvi, MARGIN[arm], rng)
            m["bias_median_vs_f0"] = float(np.median(K - K0))
            m["bias_dictionary_median"] = float(np.median(K) - np.median(K0))
            # region-level false gap between f and f=0 at a common rate (same geometries)
            gaps = []
            for _ in range(400):
                g = rng.choice(K.shape[0], 1024)
                c = rng.integers(0, 3)
                gaps.append(abs(np.median(K[g, c, rng.integers(0, 10, 1024)]) - np.median(K0[g, c, rng.integers(0, 10, 1024)])))
            m["false_gap_vs_f0"] = float((np.array(gaps) > MARGIN[arm]).mean())
            res["csf"][f"{arm}|{f:g}"] = m
            log(f"  {arm} CSF f={f:<4g} bias {m['bias_median_vs_f0']:+.3f} (dict-wide {m['bias_dictionary_median']:+.3f}), "
                f"false gap vs f=0 {m['false_gap_vs_f0']:.3f}, recovery {m['recovery']:.3f}")
    # decisions
    dec = {}
    v0 = {a: res["metrics"][f"{a}|V0_baseline"] for a in ARMS}
    class1 = [n for n in CFG["variants"]["class1"] if n != "V0_baseline" and (n != "V4_magnitude_rician" or jensen_class1)]
    for n in [x for x in CFG["variants"]["class1"] + CFG["variants"]["class2"] if x != "V0_baseline"]:
        mm = {a: res["metrics"].get(f"{a}|{n}") for a in ARMS}
        if any(v is None for v in mm.values()):
            continue
        removes = var_rows[n]["opposite"] <= 45 if n in var_rows else None
        rec = []
        for a in ARMS:
            if v0[a]["recovery"] >= 0.95:
                rec.append(mm[a]["slope"] >= 1.25 * v0[a]["slope"] and mm[a]["recovery"] >= v0[a]["recovery"] - 0.01)
            else:
                rec.append(mm[a]["recovery"] - v0[a]["recovery"] >= 0.05)
        fg = [max(mm[a]["false_random"], mm[a]["false_geometry"]) <= max(v0[a]["false_random"], v0[a]["false_geometry"]) + 0.01
              for a in ARMS]
        dec[n] = dict(class1=n in class1, removes_inversion=removes, improves_recovery=bool(all(rec)), no_extra_false=bool(all(fg)),
                      all_three=bool(removes and all(rec) and all(fg)),
                      recovery_gain={a: mm[a]["recovery"] - v0[a]["recovery"] for a in ARMS},
                      max_false={a: max(mm[a]["false_random"], mm[a]["false_geometry"]) for a in ARMS})
        log(f"  decision {n:30s} class1 {dec[n]['class1']}; removes {removes}; recovery {all(rec)} "
            f"(gain {dec[n]['recovery_gain']['A1_D19']:+.3f}/{dec[n]['recovery_gain']['A2_D49']:+.3f}); no extra false {all(fg)}")
    acq = {}
    for n in ["V0_baseline"] + class1:
        mm = {a: res["metrics"][f"{a}|{n}"] for a in ARMS}
        acq[n] = bool(all(mm[a]["recovery"] >= 0.80 and mm[a]["false_geometry"] <= 0.05 for a in ARMS))
    res["decisions"] = dec
    res["branch1_flag"] = [n for n in class1 if dec[n]["all_three"]]
    res["acquisition_justified"] = acq
    res["v0_ceiling"] = {a: v0[a]["recovery"] >= 0.95 for a in ARMS}
    log(f"  V0 at ceiling (>= 0.95): {res['v0_ceiling']}; line-170 branch 1 flagged by: {res['branch1_flag'] or 'none'}; "
        f"acquisition comparison justified: {acq}")
    log("  NOTE: region draws use the auditor's own RNG stream; MC SE of a 400-region proportion is <= 0.025.")
    return res


# ============================================================================ 10. erosion

def erosion_section():
    log("\n=== Stage B 5. Mask erosion (stored full-mask fits re-aggregated)")
    res = {}
    keep = {}
    medk = {}
    sel = {}
    for s, ses in ALL:
        e = npz(RAW / "B/erosion" / f"{s}_{ses}.npz")
        st1, st2 = stored(s, ses, "A1_D19"), stored(s, ses, "A2_D49")
        if not (np.array_equal(e["ras_idx"], st1["ras_idx"]) and np.array_equal(e["region"], st1["region"])
                and np.array_equal(st2["ras_idx"], st1["ras_idx"])):
            fail("B", f"erosion {s} {ses}: voxel identity differs from stored fits")
        for r in REGIONS:
            m = e["region"] == RIDX[r]
            n0 = m.sum()
            for lev in (0, 1, 2):
                k = m & (e["depth"] >= lev)
                keep[(s, ses, r, lev)] = k.sum() / n0
                for a, st in (("A1_D19", st1), ("A2_D49", st2)):
                    medk[(s, ses, r, lev, a)] = float(np.median(st["mean_kio"][k])) if k.any() else np.nan
                if lev:
                    rem = m & ~k
                    sel[(s, ses, r, lev)] = (float(np.median(e["b0"][k]) / np.median(e["b0"][rem])) if k.any() and rem.any() else np.nan,
                                             float(np.median(st1["mean_vi"][k]) - np.median(st1["mean_vi"][rem])) if k.any() and rem.any() else np.nan)
    for r in REGIONS:
        for lev in (0, 1, 2):
            ret = [keep[(s, ses, r, lev)] for s, ses in ALL]
            a1 = [medk[(s, "ses-01", r, lev, "A1_D19")] for s in FIRST]
            a2 = [medk[(s, "ses-01", r, lev, "A2_D49")] for s in FIRST]
            row = dict(median_retention=float(np.median(ret)), min_retention=float(np.min(ret)),
                       opposite=opp_count(a1, a2) if np.all(np.isfinite(a1 + a2)) else None)
            if lev:
                row["class1"] = row["median_retention"] >= 0.25
                row["b0_ratio_median"] = float(np.nanmedian([sel[(s, ses, r, lev)][0] for s, ses in ALL]))
                row["vi_diff_median"] = float(np.nanmedian([sel[(s, ses, r, lev)][1] for s, ses in ALL]))
            res[f"{r}|{lev}"] = row
            log(f"  {r} depth {lev}: retention median {row['median_retention']:.3f} min {row['min_retention']:.3f}; "
                f"opposite {row['opposite']}" + (f"; Class {'1' if row['class1'] else '2'}; b0 ratio {row['b0_ratio_median']:.3f}, "
                                                 f"vi diff {row['vi_diff_median']:+.4f}" if lev else ""))
    return res


# ============================================================================ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-v23", action="store_true")
    ap.add_argument("--draft-dir", default=None, help="debug runs: write all outputs here instead of the audit folder (no lock)")
    a = ap.parse_args()
    outdir = Path(a.draft_dir) if a.draft_dir else HERE
    t0 = time.time()
    log(f"Blind verifier for {rel(STUDY)}; started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    integ = check_integrity()
    tests = None if a.skip_tests else run_tests()
    cands = {"A1_D19": Cand(LIB, 19, [2400, 4750, 6000]), "A2_D49": Cand(LIB, 49, [2300, 4250, 6750])}
    cands0 = {"A1_D19": Cand(LIB0, 19, [2400, 4750, 6000]), "A2_D49": Cand(LIB0, 49, [2300, 4250, 6750])}
    for k, c in cands.items():
        if c.n != 74613:
            fail("A", f"independent candidate count {k} = {c.n}")
    noise = noise_section()
    rep, med_full, ras_order = replay_section(cands)
    sa, pa, pfull = stage_a_perturb(med_full, ras_order, cands)
    rdr2 = rdr2_section(cands0)
    timing = timing_section()
    nonfin_A = [k for k in integ["nonfinite"] if k.startswith("A/")]
    stop_t = []
    if FAILS["A_integrity"]:
        stop_t.append("integrity: " + "; ".join(FAILS["A_integrity"][:10]))
    if sa["sampling"]["fail"]:
        stop_t.append("sampling")
    if sa["validation"]["fail"]:
        stop_t.append("full-mask validation: " + "; ".join(sa["validation"]["failures"]))
    if timing["projected_B_h"] > 8:
        stop_t.append(f"projected Stage B {timing['projected_B_h']:.2f} h > 8 h")
    gate = "STOP-T" if stop_t else ("STOP-S" if sa["stop_s"] else "CONTINUE")
    log(f"\n=== Independent Stage A gate: {gate} {stop_t}; mechanism {sa['mechanism']['classification']}")
    sb = stage_b_perturb(med_full, ras_order, cands, pa)
    s3 = step3_section(pa)
    var = variants_section(cands, pa, noise["V4_class1"], a.skip_v23)
    ctl = controls_section(noise["V4_class1"], var["rows"])
    ero = erosion_section()

    TABLES.update(integrity=integ, tests=tests, noise=noise, replay=rep, stageA=sa, rdr2=rdr2, timing=timing,
                  stageB_perturb=sb, step3=s3, variants=var, controls=ctl, erosion=ero, fails=FAILS)

    R = rel(RAW)
    br = {
        "_meta": dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), verifier=rel(Path(__file__)),
                      study=rel(STUDY), prereg_lines="prereg.md:1-334 (deviation log not read in Step 1)",
                      note="Class 1 from raw/A, raw/B Class 1 arrays; Class 2 listed separately; numbers recomputed "
                           "independently (own candidate build, own posterior, own order, own attribution, own Shapley, own "
                           "region draws)."),
        "class1": {
            "A0_integrity": dict(verdict="PASS" if not FAILS["A_integrity"] else "FAIL", failures=FAILS["A_integrity"],
                                 missing=[m for m in integ["missing"] if m.startswith("A/")],
                                 nonfinite=nonfin_A, code_sha_by_folder={k: v for k, v in integ["code_sha_by_folder"].items()},
                                 code_sha_now=integ["hash"]["code_now"],
                                 data_subjects_hashes="UNVERIFIABLE against files (forbidden path); internally consistent: "
                                 + str(not integ["subjects_hash_consistency"]["inconsistent"]),
                                 sources=[f"{R}/A/*/*.json provenance", "prereg.md:220-224"]),
            "A1_validation_subjects": dict(verdict="PASS" if sorted(noise["validation_draw"]["replace_false"]) == [9, 12] else "FAIL",
                                           **noise["validation_draw"], sources=["config/audit_config.json:sampling", "prereg.md:67-68"]),
            "A1_noise_calibration": dict(verdict="PASS" if all(v["s0_check_max_rel"] <= 1e-4 and v["temporal_rel_diff"] <= .05
                                                               for v in noise["per_scan"].values()) else "FAIL",
                                         max_s0_check=max(v["s0_check_max_rel"] for v in noise["per_scan"].values()),
                                         max_temporal_rel_diff=max(v["temporal_rel_diff"] for v in noise["per_scan"].values()),
                                         sources=[f"{R}/A/noise/*.npz:s0_check_max_rel,sigma_temporal_rel,sigma_temporal_sidecar",
                                                  "prereg.md:77-83"]),
            "A1b_V4_averaging_bound": dict(verdict="PASS (V4 Class 1)" if noise["V4_class1"] else "FAIL (V4 Class 2)",
                                           worst_q95_ratio=noise["jensen_worst_q95_ratio"],
                                           worst_q95_gap_over_median_noise=noise["jensen_worst_q95_gap_over_median_noise"],
                                           direct_range=noise["jensen_direct_range"], threshold=0.25,
                                           worst_q95_gap_over_q95_noise=noise["jensen_worst_q95_gap_over_q95_noise"],
                                           reading="prereg.md:180 read as q95 over voxels of (gap / that voxel's shell-mean noise SD); "
                                                   "borderline: the alternative q95(gap)/q95(noise) reading passes",
                                           sources=[f"{R}/A/noise/sub-009_ses-01.npz,sub-012_ses-01.npz:jensen_*_second,_shell_noise",
                                                    "prereg.md:180"]),
            "A2_replay": dict(verdict="PASS" if (rep["worst"]["k"] <= 1e-6 and rep["worst"]["vi"] <= 1e-9 and rep["worst"]["rho"] <= 1e-9
                                                 and rep["worst"]["V"] <= 1e-9 and rep["worst"]["numpy"] <= 1e-8
                                                 and rep["csv"]["first_rows"] == 112 and rep["csv"]["repeat_rows"] == 112
                                                 and max(rep["csv"]["max_abs_first"], rep["csv"]["max_abs_repeat"]) <= 6e-5
                                                 and rep["opposite_full"]["cortical_GM"] == 76 and not rep["shell_deviations"]) else "FAIL",
                              worst=rep["worst"], csv=rep["csv"], opposite_full=rep["opposite_full"],
                              order_reproduced=rep["order_reproduced"], shell_deviations=rep["shell_deviations"],
                              sources=[f"{R}/A/replay/*.npz:replay,stored,signal,region", rel(CSV_FIRST), rel(CSV_REP),
                                       "prereg.md:84-89"]),
            "A3_sampling": dict(verdict="FAIL (STOP-T)" if sa["sampling"]["fail"] else "PASS", **sa["sampling"],
                                prefix_table=rep["prefix"], sources=[f"{R}/A/perturb/*.npz:means[:,0,0]", "prereg.md:225-226"]),
            "A4_fullmask_validation": dict(verdict="FAIL (STOP-T)" if sa["validation"]["fail"] else "PASS", **sa["validation"],
                                           sources=[f"{R}/A/validate/*.npz,{R}/A/fullmask/*.npz:means", "prereg.md:227-231"]),
            "A5_attribution_numerics": dict(verdict="PASS" if all(sa["checks"]["perturb"][k] <= 1e-8 for k in ("k000", "k111", "cf_numpy", "closure"))
                                            and sa["checks"]["perturb"]["band_ok"] else "FAIL", **sa["checks"]["perturb"],
                                            sources=[f"{R}/A/perturb/*.npz:cf,ver_logp,ver_mu,band_idx,means", "prereg.md:124-130"]),
            "A6_rdr2_table": dict(verdict="PASS" if rdr2["match"] else "FAIL", rows=rdr2,
                                  sources=[f"{R}/A/controls/controlsA.npz:*_rdr2_*", "config/audit_config.json:controls.rdr2_expected"]),
            "A7_projected_time": dict(verdict="PASS" if timing["projected_B_h"] <= 8 else "FAIL (STOP-T)", **timing,
                                      sources=[f"{R}/A/*/*.json:wall_s", "prereg.md:232,309"]),
            "A8_stop_s": dict(verdict="STOP-S" if sa["stop_s"] else "no redirect", counts=sa["stop_s_counts"], threshold=45,
                              sources=[f"{R}/A/perturb,fullmask,validate", "prereg.md:234-238"]),
            "A9_gate": dict(verdict=gate, stop_t_reasons=stop_t, sources=["prereg.md:218-240"]),
            "A10_mechanism": dict(verdict=sa["mechanism"]["classification"],
                                  retract_mechanism=sa["mechanism"]["classification"] != "SURVIVES", **sa["mechanism"],
                                  sources=[f"{R}/A/fullmask,validate (M1); {R}/A/perturb:cf (M2)", "prereg.md:242-250"]),
            "B0_integrity": dict(verdict="PASS" if not FAILS["B_integrity"] else "FAIL", failures=FAILS["B_integrity"],
                                 nonfinite=[k for k in integ["nonfinite"] if k.startswith("B/")],
                                 sources=[f"{R}/B/*/*.json,npz"]),
            "B1_step2_remainder": dict(verdict="REPORTED (descriptive)", cortex=sb["cortex"],
                                       controls={r: dict(reference_opposite_prefix=v["reference_opposite_prefix"],
                                                         min_opposite=min(x["opposite"] for x in v["rows"].values()))
                                                 for r, v in sb["controls"].items()},
                                       sources=[f"{R}/B/perturb_cortex,perturb_controls,perturb_repeat/*.npz:means,cf", "prereg.md:137-142"]),
            "B2_step3_attribution": dict(verdict="UNSTABLE (retract that mechanism)" if s3["unstable"] else "STABLE",
                                         cortex_range=s3["cortex_range"], span=s3["cortex_range"][1] - s3["cortex_range"][0],
                                         cortex_range_without_cutoff_005=s3.get("cortex_range_without_cutoff_0.05"),
                                         primary=s3["primary"], a8_weight=s3["a8"], adverse_prior_frozen=s3["priorfrozen"],
                                         own=s3["own_opposite"],
                                         a8_band_cortex={k: v for k, v in s3["a8_band"].items() if k.startswith("cortical")},
                                         caveat="Reference pooling implemented by the auditor from prereg.md:145-156: each scan-arm "
                                                "weighted equally (voxel mean), M_B = sum P*M / sum P; share = mean P.",
                                         sources=[f"{R}/B/step3/*.npz:*_logP,*_M,a8weights_*,priorfrozen_*", "prereg.md:143-161,257-262"]),
            "B3_step4_variants": dict(verdict=("FLAG: pursue that processing change first (" + ", ".join(ctl["branch1_flag"]) + ")")
                                      if ctl["branch1_flag"] else "NO variant meets all three",
                                      v4_class=("Class 1" if noise["V4_class1"] else "Class 2"),
                                      rows={n: dict(var["rows"][n], **({"decision": ctl["decisions"][n]} if n in ctl["decisions"] else {}))
                                            for n in CFG["variants"]["class1"] if n in var["rows"]},
                                      control_metrics={k: v for k, v in ctl["metrics"].items()
                                                       if k.split("|")[1] in CFG["variants"]["class1"] + ["V0_baseline@temporal"]},
                                      checks=var["checks"], v0_ceiling=ctl["v0_ceiling"],
                                      v4_nonfinite_cause=var["v4_nonfinite_cause"],
                                      branch1_flagged_by=ctl["branch1_flag"],
                                      sources=[f"{R}/B/variants/*.npz", f"{R}/A/controls/controlsA.npz", f"{R}/B/controls/controlsB.npz",
                                               "prereg.md:263-270"]),
            "B4_acquisition_comparison": dict(verdict={k: ("justified" if v else "not justified") for k, v in ctl["acquisition_justified"].items()},
                                              sources=[f"{R}/A/controls,B/controls", "prereg.md:271-274"]),
            "B5_csf": dict(verdict="REPORTED", rows=ctl["csf"], sources=[f"{R}/B/controls/controlsB.npz:*_csf*", "prereg.md:213-214"]),
            "B6_erosion": dict(verdict="REPORTED", rows={k: v for k, v in ero.items() if not k.endswith("|0") and v.get("class1")},
                               class2_levels=[k for k, v in ero.items() if not k.endswith("|0") and not v.get("class1")],
                               sources=[f"{R}/B/erosion/*.npz:depth,b0", "analysis/cdmd_cohort/finegrid/fits", "prereg.md:165-169,275-276"]),
        },
        "class2": {
            "variants": {n: var["rows"][n] for n in CFG["variants"]["class2"] if n in var["rows"]},
            "V4_if_bound_fails": None if noise["V4_class1"] else var["rows"].get("V4_magnitude_rician"),
            "control_metrics": {k: v for k, v in ctl["metrics"].items() if k.split("|")[1] in CFG["variants"]["class2"]},
            "decisions_class2_variants": {n: d for n, d in ctl["decisions"].items() if not d["class1"]},
            "half_steps": {k: dict(h1=v["half_60_65"], h2=v["half_65_70"]) for k, v in ctl["metrics"].items()},
            "voxel_level": {k: dict(voxel_correct_sign=v["voxel_correct_sign"], voxel_median_step=v["voxel_median_step"])
                            for k, v in ctl["metrics"].items()},
            "erosion_lt25": {k: v for k, v in ero.items() if not k.endswith("|0") and not v.get("class1")},
            "snr_association": var["snr_association"],
        },
        "unverifiable": [
            "data/subjects/** inputs (per-direction sources, prep arms, masks, segmentations, sidecars): hashes only "
            "checked for cross-job consistency; signal assembly from them not recomputed (forbidden path).",
            "Noise calibration numbers (thermal sigma, streamed-b0 check, Jensen gaps) are read from raw/A/noise, not "
            "recomputed from the per-direction source (forbidden path).",
            "Erosion depth labels (need the segmentation) are not recomputed; only re-aggregation is.",
            "Synthetic-control noisy inputs are not regenerated (the generated arrays are not stored); region-level metrics "
            "are recomputed from the stored per-geometry posterior means with the auditor's own region draws.",
        ],
        "wall_s": round(time.time() - t0, 1),
    }
    br["class1"]["tests"] = dict(verdict=("PASS" if tests and tests["returncode"] == 0 else ("NOT RUN" if tests is None else "FAIL")),
                                 **(tests or {}))
    (outdir / "independent_tables.json").write_text(json.dumps(TABLES, indent=1, default=_js), encoding="utf-8")
    out = outdir / "independent_branches.json"
    if out.exists():
        out = outdir / "independent_branches_rerun.json"
        log(f"independent_branches.json is locked; writing {out.name}")
    out.write_text(json.dumps(br, indent=1, default=_js), encoding="utf-8")
    log(f"\nwrote {out}; total {time.time() - t0:.0f} s")
    log(f"integrity failures: A {len(FAILS['A_integrity'])}, B {len(FAILS['B_integrity'])}")
    (outdir / "verify_output.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    sys.exit(1 if (FAILS["A_integrity"] or FAILS["B_integrity"]) else 0)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


if __name__ == "__main__":
    main()
