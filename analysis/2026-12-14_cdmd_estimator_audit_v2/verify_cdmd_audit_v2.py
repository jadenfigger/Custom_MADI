"""Standalone verifier for the CDMD estimator audit v2. Recomputes every reported number from raw/ outputs,
re-implements the key algorithms independently (voxel order, posterior, band split, counterfactuals, Shapley,
pair statistics), checks provenance, completeness, identity and finiteness, and exits with status 1 on ANY
integrity failure. For Stage A it also writes gate/stage_A_gate.json (decision for Stage B).

  python analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py --stage A   (or B)
Run with PYTHONDONTWRITEBYTECODE=1; save stdout as verify_stage<X>_output.txt.
It does not import the study's src/ for any computed quantity (only the original project code paths).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, REPO / "scripts", REPO / "analysis/cdmd_cohort/scripts", REPO / "analysis/cdmd_cohort/pi_update"):
    sys.path.insert(0, str(_p))
CODE_FILES = ["src/core.py", "src/attribution.py", "src/variants.py", "src/controls.py", "run_stage.py"]


class Integrity:
    def __init__(self):
        self.failures = []

    def check(self, ok, msg):
        if not bool(ok):
            self.failures.append(msg)
            print(f"  FAIL: {msg}")
        return bool(ok)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CONFIG = HERE / "config" / "audit_config.json"


def load_cfg():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def subs(n, ses):
    return [(f"sub-{i:03d}", ses) for i in range(1, n + 1)]


# --------------------------------------------------------------------------- independent algorithms

def strat_order(ras, shape, nz=4):
    """Independent re-implementation of the preregistered voxel order."""
    ras = np.asarray(ras, np.int64)
    x, y, z = np.unravel_index(ras, shape)
    st = (2 * (x >= np.median(x)) + (y >= np.median(y))) * nz + np.searchsorted(
        np.quantile(z, np.linspace(0, 1, nz + 1)[1:-1]), z, side="right")

    def vdc(i):
        v, d = 0.0, 0.5
        while i:
            v, i, d = v + d * (i & 1), i >> 1, d / 2
        return v
    lists = []
    for s in range(4 * nz):
        pos = np.flatnonzero(st == s)
        pos = pos[np.argsort(ras[pos], kind="stable")]
        lists.append(list(pos[np.argsort([vdc(i) for i in range(len(pos))], kind="stable")]))
    out = []
    for k in range(max(map(len, lists), default=0)):
        out += [lst[k] for lst in lists if k < len(lst)]
    return np.array(out, np.int64)


def opp(x, y):
    i, j = np.triu_indices(len(x), 1)
    dx, dy = np.asarray(x)[i] - np.asarray(x)[j], np.asarray(y)[i] - np.asarray(y)[j]
    return int((dx * dy < 0).sum()), int(len(dx))


def loo_opp(x, y):
    """Leave-one-person-out range of the opposite count (each person removed, remaining pairs)."""
    x, y = np.asarray(x), np.asarray(y)
    vals = [opp(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))]
    return min(vals), max(vals), opp(x[:-1], y[:-1])[1]


def repeat_stats(f, g):
    d = np.asarray(g) - np.asarray(f)
    sw = np.sqrt((d ** 2).sum() / (2 * len(d)))
    return d.mean(), sw, 1.96 * np.sqrt(2) * sw


def bands(geom_vi, w, off, lo=0.40):
    raw = np.floor((geom_vi - (lo - off)) / w + 1e-9).astype(int)
    return np.unique(raw, return_inverse=True)[1].ravel()


def cf_numpy(lp0, mu0, lp1, mu1, idx):
    nB = idx.max() + 1
    lP = [np.stack([logsumexp(lp[:, idx == b], 1) for b in range(nB)], 1) for lp in (lp0, lp1)]
    pi = [np.exp(lp - P[:, idx]) for lp, P in zip((lp0, lp1), lP)]
    mus = (mu0, mu1)
    out = np.empty((lp0.shape[0], 8))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                inner = np.stack([(pi[b][:, idx == B] * mus[c][:, idx == B]).sum(1) for B in range(nB)], 1)
                out[:, 4 * a + 2 * b + c] = (np.exp(lP[a]) * inner).sum(1)
    return out


def shap3(f):
    """Shapley values (P=bit 4, pi=bit 2, mu=bit 1) by explicit enumeration of the 6 orders."""
    phi = {4: 0.0, 2: 0.0, 1: 0.0}
    orders = [(4, 2, 1), (4, 1, 2), (2, 4, 1), (2, 1, 4), (1, 4, 2), (1, 2, 4)]
    for o in orders:
        S = 0
        for p in o:
            phi[p] += (f[..., S | p] - f[..., S]) / 6.0
            S |= p
    return np.stack([phi[4], phi[2], phi[1]], -1)


# --------------------------------------------------------------------------- job inventory

def load_jobs(d: Path):
    jobs = {}
    for js in sorted(d.glob("*.json")):
        meta = json.loads(js.read_text(encoding="utf-8"))
        with np.load(js.with_suffix(".npz"), allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        jobs[js.stem] = (meta, arr)
    return jobs


def replay_match(rep, ref, tol) -> tuple:
    """Reference-state outputs (k_io, rho, V, v_i) vs the Step 1 replay, at the prereg section 3 per-output replay
    tolerances. DEVIATIONS.md 2026-12-15: replaces an absolute 1e-9 on all four columns, which rho (~1e6) cannot meet
    at float64 precision."""
    d = np.abs(np.asarray(rep, float) - np.asarray(ref, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(d == 0, 0.0, d / np.abs(np.asarray(rep, float)))
    worst = (float(d[:, 0].max()), float(rel[:, 1].max()), float(rel[:, 2].max()), float(d[:, 3].max()))
    ok = (worst[0] <= tol["replay_kio_abs"] and worst[1] <= tol["replay_rho_rel"]
          and worst[2] <= tol["replay_V_rel"] and worst[3] <= tol["replay_vi_abs"])
    return bool(ok), "k_io abs {:.2e}, rho rel {:.2e}, V rel {:.2e}, v_i abs {:.2e}".format(*worst)


def check_job_integrity(I, name, meta, arr, npz_path, cur, _unused=None, fitting=True):
    prov = meta.get("provenance", {})
    for k in ("config_sha256", "code_sha256", "library_sha256"):
        I.check(prov.get(k) == cur[k], f"{name}: {k} differs from the current {k.split('_')[0]}")
    I.check(sha(npz_path) == meta.get("npz_sha256"), f"{name}: npz hash mismatch")
    for k, v in arr.items():
        if v.dtype.kind == "f":
            I.check(np.isfinite(v).all(), f"{name}: non-finite values in {k}")
    if fitting:
        g = meta.get("trust_floor_guard", {})
        I.check(g.get("guard_active") is True and g.get("calls") == 0, f"{name}: trust-floor guard not clean")
        nc = meta.get("n_candidates")
        ncs = list(nc.values()) if isinstance(nc, dict) else [nc]
        I.check(all(n == cur["expected_candidates"] for n in ncs),
                f"{name}: candidate count {nc} != {cur['expected_candidates']} (trust floor or support changed)")


class Ctx:
    def __init__(self, stage, root):
        self.stage, self.root, self.cfg = stage, root, load_cfg()
        self.no_gate = False
        self.I = Integrity()
        h = hashlib.sha256()
        for rel in CODE_FILES:
            h.update(rel.encode())
            h.update((HERE / rel).read_bytes())
        with np.load(REPO / self.cfg["library"]) as z:
            e = self.cfg["estimator"]
            nexp = int(((z["vis"] >= e["vi_min"]) & (z["vis"] <= e["vi_max"]) & ~z["is_free_water"]).sum())
        self.cur = dict(config_sha256=sha(CONFIG), code_sha256=h.hexdigest(),
                        library_sha256=sha(REPO / self.cfg["library"]), expected_candidates=nexp)
        self._hash_cache = {}

    def input_hash(self, key, name):
        return None  # inputs are re-hashed in check_inputs() from the paths recorded by the runner's own rules

    def stored(self, sub, ses, arm):
        with np.load(REPO / self.cfg["stored_fits"] / f"{sub}_{ses}_{arm}.npz") as z:
            return {k: z[k] for k in z.files}


def input_path(ctx, key, meta):
    """Reconstruct the file behind a provenance input key (independently of the runner). None = unknown key."""
    import common as C
    sub, ses = meta.get("sub"), meta.get("ses", "ses-01")
    cfg = ctx.cfg
    if key in ("mask", "seg"):
        return C.seg_files(sub, ses, "real")[0 if key == "mask" else 1]
    if key.endswith("_nii") or key.endswith("_bval"):
        part, rest = key.split("_", 1)
        arm, tail = rest.rsplit("_D", 1)
        pre = "part-real_" if part == "real" else ""
        return C.PREP / sub / ses / "dwi" / "arms" / (f"{sub}_{ses}_{pre}arm-{arm}_acq-delta{tail.split('_')[0]}_dwi"
                                                      + (".nii.gz" if key.endswith("_nii") else ".bval"))
    if key == "stored_fit":
        return REPO / cfg["stored_fits"] / f"{sub}_{ses}_{meta['arm']}.npz"
    if key.startswith("stored_"):
        return REPO / cfg["stored_fits"] / f"{sub}_{ses}_A1_D19.npz"
    src = REPO / "data/subjects/cdmd" / str(sub) / ses / "dwi" / f"{sub}_{ses}_part-real_dwi"
    simple = {"src": Path(f"{src}.nii.gz"), "bval": Path(f"{src}.bval"), "delta": Path(f"{src}.delta"),
              "prep_b0": C.prep_file(sub, ses, "real", 19) if sub else None,
              "sigma_summary": REPO / cfg["calibration"]["sigma_summary"],
              "original_library": REPO / cfg["controls"]["original_library"],
              "noise": ctx.root / "A" / "noise" / f"{sub}_{ses}.npz"}
    if key in simple:
        return simple[key]
    if key.startswith("noise_"):
        return ctx.root / "A" / "noise" / (key[len("noise_"):] + ".npz")
    return None


def check_inputs(ctx, part_jobs, label):
    """Re-hash every provenance input; an input the verifier cannot reconstruct is itself a failure."""
    cache = ctx._hash_cache
    for name, (meta, _arr) in part_jobs.items():
        for k, h in meta["provenance"]["inputs"].items():
            p = input_path(ctx, k, meta)
            if not ctx.I.check(p is not None and Path(p).is_file(), f"{label}/{name}: cannot locate input {k}"):
                continue
            if str(p) not in cache:
                cache[str(p)] = sha(Path(p))
            ctx.I.check(cache[str(p)] == h, f"{label}/{name}: input {k} hash differs ({Path(p).name})")


# --------------------------------------------------------------------------- Stage A sections

def section_noise(ctx):
    print("\n## Noise calibration (raw/A/noise)")
    cfg, I = ctx.cfg, ctx.I
    jobs = load_jobs(ctx.root / "A" / "noise")
    want = [f"{s}_{ses}" for s, ses in subs(cfg["first_visits"], "ses-01") + subs(cfg["repeats"], "ses-02")]
    I.check(sorted(jobs) == sorted(want), f"noise: jobs {sorted(set(want) - set(jobs))} missing")
    check_inputs(ctx, jobs, "noise")
    for name, (meta, arr) in jobs.items():
        check_job_integrity(I, f"noise/{name}", meta, arr, ctx.root / "A" / "noise" / f"{name}.npz", ctx.cur,
                            ctx.input_hash, fitting=False)
        I.check(arr["s0_check_max_rel"] <= cfg["calibration"]["s0_check_rel"], f"noise/{name}: streamed b0 mismatch")
        I.check(abs(arr["sigma_temporal_rel"] / arr["sigma_temporal_sidecar"] - 1) <= cfg["calibration"]["temporal_check_rel"],
                f"noise/{name}: temporal sigma does not reproduce the sidecar")
        I.check(np.median(arr["sigma_abs_pairs"]) == arr["sigma_abs"] and arr["sigma_abs"] > 0, f"noise/{name}: sigma_abs")
    print("scan            thermal sigma/S0 (cortex)  temporal sigma/S0  ratio")
    rows = {}
    for name, (_m, a) in sorted(jobs.items()):
        th = float(a["sigma_abs"] / a["s0_cortex_median"])
        rows[name] = th
        print(f"{name:15s} {th:.4f}                     {float(a['sigma_temporal_rel']):.4f}             "
              f"{th / float(a['sigma_temporal_rel']):.2f}")
    jen = {}
    for s in cfg["jensen"]["subjects"]:
        meta, a = jobs.get(f"{s}_ses-01", (None, None))
        if a is None:
            continue
        print(f"Rician-averaging bound {s}: q95 over cortex voxels of gap / shell-mean noise SD")
        for k in sorted(x for x in a if x.endswith("_second")):
            base = k[:-len("_second")]
            r2 = np.quantile(a[k] / a[base + "_shell_noise"], 0.95)
            rd = np.quantile(a[base + "_direct"] / a[base + "_shell_noise"], 0.95)
            jen[f"{s}_{base}"] = float(r2)
            print(f"  {base:22s} second-order {r2:.3f}   direct (noise-inflated, conservative) {rd:.3f}")
    v4_class1 = bool(jen) and all(v <= cfg["jensen"]["class1_if_q95_gap_below_fraction_of_shell_noise"] for v in jen.values())
    print(f"V4 magnitude comparison class: {'Class 1' if v4_class1 else 'Class 2 (exploratory)'}")
    return dict(thermal=rows, v4_class1=v4_class1, jobs=jobs)


def medians_by_region(arr_region, vals, ri):
    return float(np.median(vals[arr_region == ri]))


def section_replay(ctx):
    print("\n## Step 1 replay (raw/A/replay, full masks)")
    import posterior_width as PW
    import prior_explainer as PE
    from madi.fitters import prepare_bayes_candidates
    from madi.library import load_library, load_library_meta
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / "A" / "replay"
    jobs = load_jobs(d)
    scans = subs(cfg["first_visits"], "ses-01") + subs(cfg["repeats"], "ses-02")
    want = [f"{s}_{ses}_{a}" for s, ses in scans for a in cfg["primary_arms"]]
    I.check(sorted(jobs) == sorted(want), f"replay: missing jobs {sorted(set(want) - set(jobs))}")
    check_inputs(ctx, jobs, "replay")
    tol = cfg["tolerance"]
    lib_p = str(REPO / cfg["library"])
    lib, meta_l = load_library(lib_p), load_library_meta(lib_p)
    cand = {}
    worst = np.zeros(4)
    med = {}
    RI = cfg["stored_region_index"]
    for name, (meta, a) in jobs.items():
        sub, ses, arm = meta["sub"], meta["ses"], meta["arm"]
        check_job_integrity(I, f"replay/{name}", meta, a, d / f"{name}.npz", ctx.cur, ctx.input_hash)
        st = ctx.stored(sub, ses, arm)
        keep = np.isin(st["region"], [RI[r] for r in cfg["regions"]])
        if cfg["replay_n"] is None:
            I.check(np.array_equal(np.sort(a["ras_idx"]), np.sort(st["ras_idx"][keep])),
                    f"replay/{name}: voxel set is not the complete stored region set")
        else:
            import common as C
            import nibabel as nib
            shp = nib.as_closest_canonical(nib.load(str(C.seg_files(sub, ses, "real")[0]))).shape[:3]
            st1 = ctx.stored(sub, ses, "A1_D19")
            exp = np.concatenate([st1["ras_idx"][np.flatnonzero(st1["region"] == RI[r])][
                strat_order(st1["ras_idx"][st1["region"] == RI[r]], shp)[:cfg["replay_n"]]] for r in cfg["regions"]])
            I.check(np.array_equal(a["ras_idx"], exp), f"replay/{name}: voxels are not the preregistered prefix")
        loc = {v: i for i, v in enumerate(st["ras_idx"])}
        sp = np.array([loc[v] for v in a["ras_idx"]])
        I.check(np.array_equal(a["region"], st["region"][sp]), f"replay/{name}: anatomical labels differ from stored")
        stv = np.c_[st["mean_kio"][sp], st["mean_rho"][sp], st["mean_V"][sp], st["mean_vi"][sp]]
        err = np.abs(a["replay"] - stv).max(0)
        dd = np.abs(a["replay"] - stv)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(dd == 0, 0.0, dd / np.abs(stv)).max(0)   # stored 0 with a nonzero difference -> inf, fails
        worst = np.maximum(worst, [err[0], rel[1], rel[2], err[3]])
        I.check(err[0] <= tol["replay_kio_abs"] and err[3] <= tol["replay_vi_abs"] and rel[1] <= tol["replay_rho_rel"]
                and rel[2] <= tol["replay_V_rel"], f"replay/{name}: replay tolerance failed {err} {rel}")
        I.check(len(meta["fit_triples"]) == 3 and all(int(t[1]) == cfg["arms"][arm][0] for t in meta["fit_triples"]),
                f"replay/{name}: unexpected fit_triples")
        # independent recompute through the original cohort code path for 64 voxels
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            measured, ft, mask_idx, shape, mask_path = PW.load_arm(sub, arm, meta_l["b_values"], ses=ses)
        rows = PE.native_rows(mask_path, mask_idx, shape, a["ras_idx"][:64])
        I.check(np.array_equal(np.asarray(measured)[rows], a["signal"][:64]), f"replay/{name}: signal differs")
        key = tuple(map(tuple, ft))
        if key not in cand:
            L, k, r, V, q = prepare_bayes_candidates(lib, lib_delta_pairs=meta_l["delta_pairs"], lib_b_values=meta_l["b_values"],
                                                     n_b=meta_l["n_b"], fit_triples=ft, vi_min=0.40, vi_max=0.99,
                                                     rho_max=None, include_free_water=False)
            cand[key] = (np.asarray(L, float), np.asarray(q, float), np.asarray(k, float))
        L, q, k = cand[key]
        I.check(len(q) == ctx.cur["expected_candidates"], f"replay/{name}: candidate count")
        kn = PE.posterior(np.asarray(measured, float)[rows], L, q) @ k
        I.check(np.abs(kn - a["replay"][:64, 0]).max() <= tol["independent_numpy_kio_abs"],
                f"replay/{name}: independent numpy posterior differs")
        for r in cfg["regions"]:
            med[(sub, ses, arm, r)] = medians_by_region(a["region"], a["replay"][:, 0], RI[r])
    print(f"max replay error: k_io {worst[0]:.2e} s^-1, rho rel {worst[1]:.2e}, V rel {worst[2]:.2e}, v_i {worst[3]:.2e}")
    # CSV coverage
    rows = list(csv.DictReader((REPO / cfg["reference_csv"]["first"]).open(encoding="utf-8-sig")))
    rep = list(csv.DictReader((REPO / cfg["reference_csv"]["repeat"]).open(encoding="utf-8-sig")))
    n_first = n_rep = 0
    w = 0.0
    for row in rows:
        k = (row["sub"], "ses-01", row["arm"], row["region"])
        if row["arm"] in cfg["primary_arms"] and row["region"] in cfg["regions"]:
            if k[0] <= f"sub-{cfg['first_visits']:03d}" and I.check(k in med, f"CSV row {k} has no replayed median"):
                w = max(w, abs(med[k] - float(row["mean_kio"])))
                n_first += 1
    for row in rep:
        k = (row["sub"], row["ses"], row["arm"], row["region"])
        if row["arm"] in cfg["primary_arms"] and row["region"] in cfg["regions"]:
            lim = cfg["first_visits"] if k[1] == "ses-01" else cfg["repeats"]
            if k[0] <= f"sub-{lim:03d}" and k[0] <= f"sub-{cfg['repeats']:03d}" and I.check(k in med, f"repeat CSV row {k} has no replayed median"):
                w = max(w, abs(med[k] - float(row["kio"])))
                n_rep += 1
    nf, nr = cfg["first_visits"] * 2 * len(cfg["regions"]), 2 * cfg["repeats"] * 2 * len(cfg["regions"])
    if not cfg["smoke"]:
        I.check(n_first == nf and n_rep == nr, f"CSV coverage {n_first}/{nf} first-visit, {n_rep}/{nr} repeat-table rows")
        I.check(w <= tol["csv_median_abs"], f"replayed medians differ from stored CSV by {w:.2e}")
    print(f"CSV coverage: {n_first}/{nf} first-visit rows, {n_rep}/{nr} repeat-table rows; max |median - CSV| {w:.2e} s^-1")
    # shell counts
    dev = []
    for name, (meta, _a) in jobs.items():
        for D, c in meta["shell_counts"].items():
            used = {f"{t[2]:g}" for t in meta["fit_triples"]}
            dev += [(name, D, b, n) for b, n in c["shells"].items() if b in used and n != (32 if b in ("2300",) else 64)]
            if c["n_b0"] != 50:
                dev.append((name, D, "b0", c["n_b0"]))
    print("fitted-shell direction-count deviations:", dev or "none")
    I.check(dev == [("sub-002_ses-02_A1_D19", "19", "6000", 60)], "shell-count deviations differ from the recorded exception")
    # ordering tables
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    print("\nregion             A1 vs A2 first-visit opposite pairs (full masks)")
    for r in cfg["regions"]:
        print(f"{r:18s} {opp([med[(s, 'ses-01', 'A1_D19', r)] for s in f1], [med[(s, 'ses-01', 'A2_D49', r)] for s in f1])}")
    o = opp([med[(s, 'ses-01', 'A1_D19', 'cortical_GM')] for s in f1], [med[(s, 'ses-01', 'A2_D49', 'cortical_GM')] for s in f1])
    if not cfg["smoke"]:
        I.check(o == (76, 91), f"cortical first-visit opposite pairs {o} != (76, 91) reported in the RDR")
    print(f"\ncortical_GM repeat statistics, all {cfg['repeats']} repeats vs excluding", "_".join(cfg["missing_direction_scan"]))
    for excl in (False, True):
        keep = [s for s, _ in subs(cfg["repeats"], "ses-02") if not (excl and s == cfg["missing_direction_scan"][0])]
        for arm in cfg["primary_arms"]:
            f = [med[(s, "ses-01", arm, "cortical_GM")] for s in keep]
            g = [med[(s, "ses-02", arm, "cortical_GM")] for s in keep]
            sh, sw, m = repeat_stats(f, g)
            print(f"  {'excl' if excl else 'all '} {arm}: n {len(keep)} shift {sh:+.3f} s_w {sw:.3f} margin {m:.3f} "
                  f"repeat opposite {opp(f, g)}")
        a1f, a2f = [[med[(s, "ses-01", a, "cortical_GM")] for s in keep] for a in cfg["primary_arms"]]
        a1g, a2g = [[med[(s, "ses-02", a, "cortical_GM")] for s in keep] for a in cfg["primary_arms"]]
        print(f"  {'excl' if excl else 'all '} cross A1.1 vs A2.2 {opp(a1f, a2g)}, A2.1 vs A1.2 {opp(a2f, a1g)}")
    print("\nper-scan cortical medians (s^-1): scan A1 A2")
    for s, ses in scans:
        print(f"  {s} {ses} {med[(s, ses, 'A1_D19', 'cortical_GM')]:.3f} {med[(s, ses, 'A2_D49', 'cortical_GM')]:.3f}")
    return dict(med=med, jobs=jobs)


def section_sampling(ctx, rp):
    print("\n## Nested sampling convergence (cortex, from the full-mask replay)")
    cfg, I = ctx.cfg, ctx.I
    import common as C
    import nibabel as nib
    out = {}
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    pref = cfg["sampling"]["prefixes"]
    meds = {n: {} for n in pref + ["full"]}
    orders = {}
    for name, (meta, a) in rp["jobs"].items():
        sub, ses, arm = meta["sub"], meta["ses"], meta["arm"]
        st = ctx.stored(sub, ses, "A1_D19")
        pos = np.flatnonzero(st["region"] == 0)
        shape = nib.as_closest_canonical(nib.load(str(C.seg_files(sub, ses, "real")[0]))).shape[:3]
        if (sub, ses) not in orders:
            orders[(sub, ses)] = st["ras_idx"][pos[strat_order(st["ras_idx"][pos], shape)]]
        loc = {v: i for i, v in enumerate(a["ras_idx"])}
        ncx = int((a["region"] == 0).sum())
        ordr = orders[(sub, ses)][:ncx]
        if not I.check(set(ordr.tolist()) == set(a["ras_idx"][a["region"] == 0].tolist()),
                       f"sampling/{name}: replayed cortex is not a prefix of the preregistered order"):
            continue
        ordered = a["replay"][[loc[v] for v in ordr], 0]
        for n in pref:
            meds[n][(sub, ses, arm)] = float(np.median(ordered[:n]))
        meds["full"][(sub, ses, arm)] = float(np.median(ordered))
    lim = cfg["gate"]["sample_median_abs"]
    dev = {n: max(abs(meds[n][k] - meds["full"][k]) for k in meds["full"] if k[1] == "ses-01") for n in pref}
    for n in pref:
        o = opp([meds[n][(s, "ses-01", "A1_D19")] for s in f1], [meds[n][(s, "ses-01", "A2_D49")] for s in f1])
        print(f"prefix {n:5d}: max |median - full| over first-visit scan-arms {dev[n]:.3f} s^-1; A1/A2 opposite {o}")
        out[n] = (dev[n], o)
    of = opp([meds["full"][(s, "ses-01", "A1_D19")] for s in f1], [meds["full"][(s, "ses-01", "A2_D49")] for s in f1])
    w = cfg["sampling"]["work_prefix"]
    ok = dev[w] <= lim and abs(out[w][1][0] - of[0]) <= cfg["gate"]["sample_opposite_abs"]
    print(f"work prefix {w}: criterion |median - full| <= {lim} and opposite within "
          f"{cfg['gate']['sample_opposite_abs']} of full {of}: {'PASS' if ok else 'FAIL'}")
    return dict(ok=ok, orders=orders, meds=meds, replay_jobs=rp["jobs"])


def section_perturb(ctx, rp, smp, part="perturb", stage="A", ivs=None, regions=("cortical_GM",), scans=None):
    """Signed regional-median changes, opposite pairs per intervention, attribution with independent checks."""
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / stage / part
    jobs = load_jobs(d)
    scans = scans or subs(cfg["first_visits"], "ses-01")
    want = [f"{s}_{ses}_{a}" for s, ses in scans for a in cfg["primary_arms"]]
    I.check(sorted(jobs) == sorted(want), f"{part}: missing jobs {sorted(set(want) - set(jobs))}")
    check_inputs(ctx, jobs, part)
    print(f"\n## Step 2 perturbations ({stage}/{part})")
    RI = cfg["stored_region_index"]
    tol = cfg["tolerance"]
    res = {}
    for name, (meta, a) in jobs.items():
        sub, ses, arm = meta["sub"], meta["ses"], meta["arm"]
        check_job_integrity(I, f"{part}/{name}", meta, a, d / f"{name}.npz", ctx.cur, ctx.input_hash)
        states = [str(x) for x in a["states"]]
        I.check(states == ["reference"] + list(ivs), f"{part}/{name}: states {states} not as preregistered")
        # identity across arms and with the replay at the same voxels
        other = jobs.get(name.replace(arm, [x for x in cfg["primary_arms"] if x != arm][0]))
        if other:
            I.check(np.array_equal(a["ras_idx"], other[1]["ras_idx"]) and np.array_equal(a["region"], other[1]["region"]),
                    f"{part}/{name}: voxel identity differs between arms")
        rj = rp["jobs"][f"{sub}_{ses}_{arm}"][1]
        loc = {v: i for i, v in enumerate(rj["ras_idx"])}
        ix = np.array([loc[v] for v in a["ras_idx"]])
        I.check(np.array_equal(rj["region"][ix], a["region"]), f"{part}/{name}: region labels differ from replay")
        ok, why = replay_match(rj["replay"][ix], a["means"][:, 0], tol)
        I.check(ok, f"{part}/{name}: reference != replay ({why})")
        for r in regions:
            sel = a["region"] == RI[r]
            if r == "cortical_GM" and (sub, ses) in smp["orders"] and sel.sum() < len(smp["orders"][(sub, ses)]):
                exp = smp["orders"][(sub, ses)][:sel.sum()]
                I.check(np.array_equal(a["ras_idx"][sel], exp), f"{part}/{name}: cortex prefix differs from preregistered order")
            for si, iv in enumerate(states[1:], 1):
                res[(sub, ses, arm, r, iv)] = (float(np.median(a["means"][sel, si, 0])), float(np.median(a["means"][sel, 0, 0])))
        if "cf" in a:
            ai = a["attr_pos"]
            sch = [str(x) for x in a["schemes"]]
            exp_s = [f"w{w:g}_{h}" for w in cfg["attribution"]["widths"] for h in ("zero", "half")]
            I.check(sch == exp_s, f"{part}/{name}: schemes {sch}")
            gv = a["geom_vi"]
            nv = a["ver_logp"].shape[1]
            for k, sname in enumerate(sch):
                w = float(sname.split("_")[0][1:])
                ib = bands(gv, w, w / 2 if sname.endswith("half") else 0.0)
                I.check(np.array_equal(ib, a["band_idx"][k]), f"{part}/{name}: band assignment {sname} differs")
                for i in range(len(ivs)):
                    cf = a["cf"][:, k, i]
                    I.check(np.abs(cf[:, 0] - a["means"][ai, 0, 0]).max() <= tol["reconstruction_abs"], f"{part}/{name}: K(000) != reference")
                    I.check(np.abs(cf[:, 7] - a["means"][ai, i + 1, 0]).max() <= tol["reconstruction_abs"], f"{part}/{name}: K(111) != refit")
                    if k in (0, 1) or i == 0:
                        ind = cf_numpy(a["ver_logp"][0], a["ver_mu"][0], a["ver_logp"][i + 1], a["ver_mu"][i + 1], ib)
                        I.check(np.abs(ind - cf[:nv]).max() <= tol["closure_abs"] * 100, f"{part}/{name}: independent counterfactuals differ")
                    f = np.median(cf, 0)
                    phi = shap3(f)
                    I.check(abs(phi.sum() - (f[7] - f[0])) <= tol["closure_abs"], f"{part}/{name}: Shapley closure")
                    res[(sub, ses, arm, "attr", sname, ivs[i])] = dict(
                        phi=phi, total=f[7] - f[0], vox_phi_median=np.median(shap3(cf), 0),
                        vox_total_median=float(np.median(cf[:, 7] - cf[:, 0])),
                        overlap=float(np.median(a["overlap"][:, k, i])), drift=float(np.median(a["drift"][:, k, i])),
                        occupancy=float(np.median(a["ref_occupancy"][:, k])))
    # tables
    first = [s for s, ses in scans if ses == "ses-01"]
    sc = [s for s, _ in scans]
    ses0 = scans[0][1]
    for r in regions:
        print(f"\n{r}: signed change of the regional median, perturbed - reference (s^-1), per scan; opposite pairs")
        for iv in ivs:
            line = []
            for arm in cfg["primary_arms"]:
                dd = [res[(s, ses0, arm, r, iv)][0] - res[(s, ses0, arm, r, iv)][1] for s in sc]
                pos = sum(x > 0 for x in dd)
                line.append(f"{arm[:2]} [{' '.join(f'{x:+.2f}' for x in dd)}] pos {pos}/{len(dd)}")
            x = [res[(s, ses0, 'A1_D19', r, iv)][0] for s in sc]
            y = [res[(s, ses0, 'A2_D49', r, iv)][0] for s in sc]
            print(f"  {iv:20s} opposite {opp(x, y)}\n    " + "\n    ".join(line))
    return dict(res=res, jobs=jobs, scans=scans)


def attribution_table(ctx, pt, ivs, scans):
    cfg = ctx.cfg
    sch = [f"w{w:g}_{h}" for w in cfg["attribution"]["widths"] for h in ("zero", "half")]
    print("\nAttribution of the regional-median change (Shapley over P between-band, pi within-band, mu conditional rate)")
    out = {}
    for iv in ivs:
        for arm in cfg["primary_arms"]:
            for sname in sch:
                rows = [pt["res"][(s, ses, arm, "attr", sname, iv)] for s, ses in scans]
                phi = np.array([r["phi"] for r in rows])
                tot = np.array([r["total"] for r in rows])
                out[(iv, arm, sname)] = (phi, tot)
                agg = np.array([r["total"] - r["vox_total_median"] for r in rows])
                if sname == sch[0]:
                    vp = np.array([r["vox_phi_median"] for r in rows])
                    print(f"  {iv:20s} {arm} regional-median (aggregation) effect = d median - median of voxel d: "
                          f"median {np.median(agg):+.3f}, range {agg.min():+.3f}..{agg.max():+.3f}; median-of-voxel "
                          f"Shapley P {np.median(vp[:, 0]):+.3f} pi {np.median(vp[:, 1]):+.3f} mu {np.median(vp[:, 2]):+.3f}")
                if sname == sch[0] or iv.startswith("hiB_add"):
                    print(f"  {iv:20s} {arm} {sname:10s} total med {np.median(tot):+.3f} | P {np.median(phi[:, 0]):+.3f} "
                          f"pi {np.median(phi[:, 1]):+.3f} mu {np.median(phi[:, 2]):+.3f} | geometry(P+pi) same sign as total "
                          f"{int(np.sum(np.sign(phi[:, 0] + phi[:, 1]) == np.sign(tot)))}/{len(tot)}, |mu| < |P+pi| "
                          f"{int(np.sum(np.abs(phi[:, 2]) < np.abs(phi[:, 0] + phi[:, 1])))}/{len(tot)} | overlap "
                          f"{np.median([r['overlap'] for r in rows]):.4f} drift {np.median([r['drift'] for r in rows]):.2e} "
                          f"occupancy {np.median([r['occupancy'] for r in rows]):.0f}")
    return out


def section_fullmask(ctx, pt, smp):
    """Full-cortex responses: validate/ (prospectively drawn subjects, every Stage A intervention) and fullmask/
    (all other first visits, hiB_add +/-0.001). Compares each with the work-prefix response inside the same job."""
    print("\n## Full-mask perturbation responses (raw/A/validate + raw/A/fullmask) vs work prefix")
    cfg, I, G = ctx.cfg, ctx.I, ctx.cfg["gate"]
    vs = cfg["sampling"]["validation_subjects"]
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    jobs = {}
    for part, who, ivs in (("validate", vs, cfg["interventions"]["validation_full_mask"]),
                           ("fullmask", [x for x in f1 if x not in vs], cfg["interventions"]["fullmask_all_first_visits"])):
        jj = load_jobs(ctx.root / "A" / part)
        want = [f"{x}_ses-01_{arm}" for x in who for arm in cfg["primary_arms"]]
        I.check(sorted(jj) == sorted(want), f"{part}: missing {sorted(set(want) - set(jj))} / extra {sorted(set(jj) - set(want))}")
        check_inputs(ctx, jj, part)
        for name, (meta, arr) in jj.items():
            check_job_integrity(I, f"{part}/{name}", meta, arr, ctx.root / "A" / part / f"{name}.npz", ctx.cur)
            I.check([str(x) for x in arr["states"]] == ["reference"] + list(ivs), f"{part}/{name}: states")
            jobs[name] = (part, meta, arr)
    w = cfg["sampling"]["work_prefix"]
    full, pref = {}, {}
    for name, (part, meta, a) in sorted(jobs.items()):
        sub, arm = meta["sub"], meta["arm"]
        order_all = smp["orders"][(sub, "ses-01")]
        ordr = order_all[:len(a["ras_idx"])]
        I.check(set(ordr.tolist()) == set(a["ras_idx"].tolist()) and
                (cfg["validate_n"] is not None or len(ordr) == len(order_all)),
                f"{part}/{name}: voxel set is not the preregistered full cortex")
        I.check(np.all(a["region"] == 0), f"{part}/{name}: non-cortical voxels")
        rj = smp["replay_jobs"][f"{sub}_ses-01_{arm}"][1]
        rl = {v: i for i, v in enumerate(rj["ras_idx"])}
        shared = np.array([i for i, v in enumerate(a["ras_idx"]) if v in rl])
        I.check(cfg["replay_n"] is not None or len(shared) == len(a["ras_idx"]), f"{part}/{name}: voxels absent from replay")
        ok, why = replay_match(rj["replay"][[rl[v] for v in a["ras_idx"][shared]]], a["means"][shared, 0], cfg["tolerance"])
        I.check(ok, f"{part}/{name}: reference state != replay ({why})")
        loc = {v: i for i, v in enumerate(a["ras_idx"])}
        order = np.array([loc[v] for v in ordr])
        for si, iv in enumerate([str(x) for x in a["states"]][1:], 1):
            full[(sub, arm, iv)] = (float(np.median(a["means"][:, si, 0])), float(np.median(a["means"][:, 0, 0])))
            pref[(sub, arm, iv)] = float(np.median(a["means"][order[:w], si, 0]) - np.median(a["means"][order[:w], 0, 0]))
            pt_d = pt["res"][(sub, "ses-01", arm, "cortical_GM", iv)]
            I.check(abs((pt_d[0] - pt_d[1]) - pref[(sub, arm, iv)]) <= 1e-9,
                    f"{part}/{name}: work-prefix response differs from the perturb job")
    diffs = []
    print(f"scan     arm    intervention          full-mask d   prefix-{w} d")
    for (sub, arm, iv), (m1, m0) in sorted(full.items()):
        diffs.append(abs((m1 - m0) - pref[(sub, arm, iv)]))
        print(f"  {sub} {arm} {iv:20s} {m1 - m0:+.3f}        {pref[(sub, arm, iv)]:+.3f}")
    ok_med = float(np.median(diffs)) <= G["validation_median_abs_diff"]
    print(f"median |prefix d - full d| = {np.median(diffs):.3f} (criterion <= {G['validation_median_abs_diff']}), "
          f"max {np.max(diffs):.3f}")
    ok_counts = True
    fm_opp = {}
    for iv in cfg["interventions"]["fullmask_all_first_visits"]:
        sgn = 1 if "+" in iv else -1
        for arm, want_sign in (("A1_D19", sgn), ("A2_D49", -sgn)):
            nf = sum(np.sign(full[(x, arm, iv)][0] - full[(x, arm, iv)][1]) == want_sign for x in f1)
            npf = sum(np.sign(pref[(x, arm, iv)]) == want_sign for x in f1)
            ok_counts &= abs(nf - npf) <= G["validation_sign_count_abs"]
            print(f"  {iv} {arm}: proxy-direction sign in {nf}/{len(f1)} (full mask) vs {npf}/{len(f1)} (prefix)")
        of = opp([full[(x, "A1_D19", iv)][0] for x in f1], [full[(x, "A2_D49", iv)][0] for x in f1])
        op = opp([pt["res"][(x, "ses-01", "A1_D19", "cortical_GM", iv)][0] for x in f1],
                 [pt["res"][(x, "ses-01", "A2_D49", "cortical_GM", iv)][0] for x in f1])
        fm_opp[iv] = of
        ok_counts &= abs(of[0] - op[0]) <= G["validation_opposite_abs"]
        print(f"  {iv}: A1/A2 opposite pairs after intervention {of} (full mask) vs {op} (prefix)")
    ok = bool(ok_med and ok_counts)
    print(f"full-mask validation: {'PASS' if ok else 'FAIL'}")
    return dict(ok=ok, full=full, pref=pref, fm_opp=fm_opp, jobs=jobs)


def region_metrics(K, geom_vi, margin, seed, n_regions, n_vox, rates=(60, 65, 70)):
    """Synthetic regions: n_vox voxels = geometries drawn uniformly with replacement from the (support-restricted)
    dictionary; every voxel in every state takes an independently drawn noise replicate (the generator's noise is
    independent per geometry, rate and replicate). Region value = median voxel posterior mean, the same aggregation
    as the human endpoint. Up: the same geometry draw at 60 then 70; down: 70 then 60 (an independent realisation;
    mirror-symmetric in expectation, so a large up/down asymmetry flags a construction or pairing error).
    Half steps 60->65 and 65->70 are descriptive. Constant-rate false gaps: two independent uniform draws (random) and
    a low-v_i half versus a high-v_i half draw (geometry shift) at a common rate; a gap counts when the absolute
    difference of the region medians exceeds the RDR margin."""
    G, nr, R = K.shape
    ix = {r: rates.index(r) for r in rates}
    rng = np.random.default_rng(seed)
    lo, hi = np.flatnonzero(geom_vi <= np.median(geom_vi)), np.flatnonzero(geom_vi > np.median(geom_vi))

    def reg(g, rate):
        return np.median(K[g, ix[rate], rng.integers(0, R, len(g))])
    up, down, h1, h2, fr, fs, sh = [], [], [], [], [], [], []
    for _ in range(n_regions):
        g = rng.integers(0, G, n_vox)
        up.append(reg(g, 70) - reg(g, 60))
        down.append(reg(g, 60) - reg(g, 70))
        h1.append(reg(g, 65) - reg(g, 60))
        h2.append(reg(g, 70) - reg(g, 65))
        rate = rates[rng.integers(0, nr)]
        fr.append(abs(reg(g, rate) - reg(rng.integers(0, G, n_vox), rate)) > margin)
        d = reg(rng.choice(hi, n_vox), rate) - reg(rng.choice(lo, n_vox), rate)
        fs.append(abs(d) > margin)
        sh.append(d)
    up, down = np.array(up), np.array(down)
    return dict(r_up=float((up > 0).mean()), r_down=float((down < 0).mean()), r_slope=float(np.median(up) / 10.0),
                r_slope_down=float(-np.median(down) / 10.0), r_half_60_65=float((np.array(h1) > 0).mean()),
                r_half_65_70=float((np.array(h2) > 0).mean()), r_fg_random=float(np.mean(fr)),
                r_fg_shift=float(np.mean(fs)), r_shift_median=float(np.median(sh)))


def control_metrics(K, geom_vi, margin, rng_seed, n_pairs, rates=(60, 65, 70), n_regions=400, n_vox=256):
    """Voxel level (descriptive) and region level (decision metrics, see region_metrics).
    K: (G, 3 rates, R). Voxel up = 60->70 with replicate r paired to r; down = 70->60, 70[r] paired to 60[r+1]."""
    G, _, R = K.shape
    i60, i70 = rates.index(60), rates.index(70)
    up = K[:, i70, :] - K[:, i60, :]
    down = K[:, i60, np.roll(np.arange(R), -1)] - K[:, i70, :]
    rng = np.random.default_rng(rng_seed)
    g1, g2 = rng.integers(0, G, n_pairs), rng.integers(0, G, n_pairs)
    g2 = np.where(g1 == g2, (g2 + 1) % G, g2)
    fg_geom = np.mean([np.mean(np.abs(K[g1, j, :] - K[g2, j, :]) > margin) for j in range(K.shape[1])])
    fg_noise = np.mean(np.abs(K[:, :, :] - K[:, :, np.roll(np.arange(R), -1)]) > margin) if R > 1 else float("nan")
    rho = np.median([spearmanr(geom_vi, K[:, j, r]).statistic for j in range(K.shape[1]) for r in range(R)])
    return dict(up=float((up > 0).mean()), down=float((down < 0).mean()), up_med=float(np.median(up)),
                fg_geom=float(fg_geom), fg_noise=float(fg_noise), rho_vi=float(rho),
                **region_metrics(K, geom_vi, margin, rng_seed + 1, n_regions, n_vox, rates))


def section_controls(ctx, stage, tag, names):
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / stage / "controls"
    jobs = load_jobs(d)
    I.check(tag in jobs, f"controls {tag} missing")
    if tag not in jobs:
        return {}
    meta, a = jobs[tag]
    check_inputs(ctx, {tag: (meta, a)}, "controls")
    check_job_integrity(I, f"controls/{tag}", meta, a, d / f"{tag}.npz", ctx.cur, ctx.input_hash, fitting=False)
    g = meta["trust_floor_guard"]
    I.check(g.get("guard_active") is True and g.get("calls") == 0, f"controls/{tag}: trust-floor guard")
    print(f"\n## Dictionary controls ({stage}/{tag}) - internal estimator validation only")
    out = {}
    if "rdr2" in names:
        for arm, exp in cfg["controls"]["rdr2_expected"].items():
            for step, (npos, medv) in exp.items():
                s = a[f"{arm}_rdr2_{step}"]
                got = (int((s > 0).sum()), round(float(np.median(s)), 2), int((s == 0).sum()), len(s))
                I.check(got[:2] == (npos, medv) and got[2] == 0 and got[3] == 369,
                        f"RDR §2 reproduction {arm} {step}: got {got}, expected ({npos}, {medv})")
                print(f"  RDR §2 {arm} {step}: positive {got[0]}/369 median {got[1]:+.2f} (expected {npos}, {medv:+.2f})")
    for arm in cfg["primary_arms"]:
        gv = a[f"{arm}_geom_vi"]
        for n in [x for x in names if x != "rdr2"]:
            m = control_metrics(a[f"{arm}_{n}"], gv, cfg["rdr_margins"][arm], cfg["controls"]["seed"],
                                cfg["controls"]["constant_rate_pairs"], n_regions=cfg["gate"]["control_regions"],
                                n_vox=cfg["gate"]["control_region_voxels"])
            out[(arm, n)] = m
            print(f"  {arm} {n:30s} REGION: 60->70 correct {m['r_up']:.3f} 70->60 correct {m['r_down']:.3f} slope "
                  f"{m['r_slope']:.3f}/{m['r_slope_down']:.3f} | false gaps random {m['r_fg_random']:.3f} v_i-shift "
                  f"{m['r_fg_shift']:.3f} (median shift {m['r_shift_median']:+.2f}) | half steps 60->65 {m['r_half_60_65']:.3f} "
                  f"65->70 {m['r_half_65_70']:.3f}\n"
                  f"  {'':37s} voxel: 60->70 {m['up']:.3f} 70->60 {m['down']:.3f} median step {m['up_med']:+.2f} | "
                  f"|dK|>margin across geometry {m['fg_geom']:.3f} noise-only {m['fg_noise']:.3f} | "
                  f"Spearman(K, v_i) {m['rho_vi']:+.3f}")
        if any(k.startswith(f"{arm}_csf") for k in a):
            K0 = a[f"{arm}_csf0"]
            for f in cfg["controls"]["csf_fractions"]:
                Kf = a[f"{arm}_csf{f:g}"]
                m = control_metrics(Kf, gv, cfg["rdr_margins"][arm], cfg["controls"]["seed"], cfg["controls"]["constant_rate_pairs"],
                                    n_regions=cfg["gate"]["control_regions"], n_vox=cfg["gate"]["control_region_voxels"])
                bias = float(np.median(Kf - K0))
                fg = float(np.mean(np.abs(Kf - K0) > cfg["rdr_margins"][arm]))
                out[(arm, f"csf{f:g}")] = dict(m, bias=bias, fg_vs0=fg)
                rb = float(np.median(np.median(Kf, 0) - np.median(K0, 0)))
                out[(arm, f"csf{f:g}")]["region_bias"] = rb
                print(f"  {arm} CSF f={f:<4g} voxel median bias vs f=0 {bias:+.2f} s^-1 (dictionary-wide median shift "
                      f"{rb:+.2f}), voxel |dK| > margin vs f=0 {fg:.3f}; REGION 60->70 {m['r_up']:.3f} 70->60 "
                      f"{m['r_down']:.3f} slope {m['r_slope']:.3f}")
    return out


# --------------------------------------------------------------------------- Stage A gate

def project_stage_B(ctx, rp, pt, fm):
    """Stage B wall time from rates measured in Stage A (seconds per voxel-state) and exact voxel counts."""
    cfg = ctx.cfg
    w = cfg["sampling"]["work_prefix"]
    r_plain = np.median([m["wall_s"] / (m["n_vox"] * len(m["states"])) for _p, m, _a in fm["jobs"].values()])
    r_attr = np.median([m["wall_s"] / (m["n_vox"] * len(m["states"])) for m, _a in pt["jobs"].values()])
    RI = cfg["stored_region_index"]
    others = [r for r in cfg["regions"] if r != "cortical_GM"]

    def nvox(sub, ses, regs):
        st = ctx.stored(sub, ses, "A1_D19")
        return sum(min(w, int((st["region"] == RI[r]).sum())) for r in regs)
    first, rep = subs(cfg["first_visits"], "ses-01"), subs(cfg["repeats"], "ses-02")
    nst = 1 + len(cfg["interventions"]["stage_A"]) + len(cfg["interventions"]["stage_B_extra"])
    t = 2 * sum(nvox(s_, e, ["cortical_GM"]) for s_, e in first) * (1 + len(cfg["interventions"]["stage_B_extra"])) * r_attr
    t += 2 * sum(nvox(s_, e, others) for s_, e in first) * nst * r_plain
    t += 2 * sum(nvox(s_, e, cfg["regions"]) for s_, e in rep) * nst * r_plain
    t += sum(nvox(s_, e, cfg["regions"]) for s_, e in first) * 3 * r_attr
    t += 2 * sum(nvox(s_, e, ["cortical_GM"]) for s_, e in first + rep) * cfg["gate"]["variant_cost_units"] * r_plain
    meta_c = load_jobs(ctx.root / "A" / "controls")["controlsA"][0]
    t += meta_c["wall_s"] / 2 * cfg["gate"]["control_cost_units"]
    t += 15 * len(first + rep) + 30 * (len(first) + len(rep)) * 2 * 4   # erosion + per-job loading overhead
    return float(t)



def stage_A(ctx):
    cfg, I = ctx.cfg, ctx.I
    nz = section_noise(ctx)
    rp = section_replay(ctx)
    smp = section_sampling(ctx, rp)
    ivs = cfg["interventions"]["stage_A"]
    pt = section_perturb(ctx, rp, smp, "perturb", "A", ivs)
    attr = attribution_table(ctx, pt, ivs, subs(cfg["first_visits"], "ses-01"))
    fm = section_fullmask(ctx, pt, smp)
    val_ok = fm["ok"]
    ctl = section_controls(ctx, "A", "controlsA", ["rdr2", "V0_baseline", "V0_baseline@temporal"])
    G = cfg["gate"]
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    need = G["mechanism_min_scans"]
    # M1 (sign survival) on FULL masks
    def dfull(arm, iv):
        return np.array([fm["full"][(x, arm, iv)][0] - fm["full"][(x, arm, iv)][1] for x in f1])
    m1 = (np.sum(dfull("A1_D19", "hiB_add+0.001") > 0) >= need and np.sum(dfull("A2_D49", "hiB_add+0.001") < 0) >= need and
          np.sum(dfull("A1_D19", "hiB_add-0.001") < 0) >= need and np.sum(dfull("A2_D49", "hiB_add-0.001") > 0) >= need)
    # M2 (geometry attribution) on the work prefix, per bin scheme
    sch = [f"w{w:g}_{h}" for w in cfg["attribution"]["widths"] for h in ("zero", "half")]
    m2_count, m3 = 0, True
    for sname in sch:
        good = True
        for arm in cfg["primary_arms"]:
            for iv in ("hiB_add+0.001", "hiB_add-0.001"):
                phi, tot = attr[(iv, arm, sname)]
                geo = phi[:, 0] + phi[:, 1]
                good &= np.sum(np.sign(geo) == np.sign(tot)) >= need and np.sum(np.abs(phi[:, 2]) < np.abs(geo)) >= need
        m2_count += int(good)
    for arm in cfg["primary_arms"]:
        sg = np.array([np.sign(attr[("hiB_add+0.001", arm, x)][0][:, 0]) for x in sch])
        m3 &= int(np.sum(np.all(sg == sg[0], axis=0))) >= need
    m2 = m2_count >= G["mechanism_min_schemes"]
    mech = "SURVIVES" if (m1 and m2) else ("SIGN_ONLY" if m1 else "FAILS")
    print(f"\n## Mechanism classification: opposite-sign response on full masks {bool(m1)}, geometry-dominated "
          f"attribution in {m2_count}/6 bin schemes, between-band sign stable across schemes {bool(m3)} -> {mech}")
    # calibration redirect (RDR §6 row 1): full-mask counts for hiB_add, prefix counts for the other interventions
    worst = []
    for iv in ivs:
        if iv in fm["fm_opp"]:
            worst.append((fm["fm_opp"][iv][0], iv, "full mask"))
        else:
            x = [pt["res"][(s_, "ses-01", "A1_D19", "cortical_GM", iv)][0] for s_ in f1]
            y = [pt["res"][(s_, "ses-01", "A2_D49", "cortical_GM", iv)][0] for s_ in f1]
            worst.append((opp(x, y)[0], iv, f"prefix {cfg['sampling']['work_prefix']}"))
    print("A1/A2 cortical opposite pairs under each uniform intervention:", worst)
    redirect = min(worst)[0] <= G["redirect_max_opposite"]
    proj = project_stage_B(ctx, rp, pt, fm)
    cap = cfg["caps"]["stage_B_wall_hours"] * 3600
    print(f"projected Stage B wall time {proj / 3600:.2f} h (cap {cap / 3600:.1f} h)")
    reasons = []
    if I.failures:
        decision = "STOP-T"
        reasons.append(f"{len(I.failures)} integrity failures")
    if not smp["ok"]:
        decision = "STOP-T"
        reasons.append("nested-sample convergence criterion failed")
    if not val_ok:
        decision = "STOP-T"
        reasons.append("full-mask validation of work-prefix perturbation responses failed")
    if proj > cap:
        decision = "STOP-T"
        reasons.append("projected Stage B cost exceeds cap")
    if not reasons and redirect:
        decision = "STOP-S"
        reasons.append(f"a uniform Stage A intervention leaves {min(worst)[0]} opposite pairs ({min(worst)[1]}, "
                       f"{min(worst)[2]}): RDR §6 row 1 calibration redirect needs a PI ruling")
    if not reasons:
        decision = "CONTINUE"
    h = hashlib.sha256()
    for p in sorted((ctx.root / "A").rglob("*.json")):
        h.update(p.read_bytes())
    gate = dict(decision=decision, reasons=reasons, mechanism=mech, m1_sign_survival=bool(m1), m2_schemes=m2_count,
                m3_between_band_stable=bool(m3), opposite_under_interventions=worst, fullmask_opposite=fm['fm_opp'], v4_class1=nz["v4_class1"],
                sampling_ok=bool(smp["ok"]), validation_ok=bool(val_ok), projected_stage_B_hours=proj / 3600,
                integrity_failures=I.failures, stage_A_outputs_sha256=h.hexdigest())
    (HERE / "gate").mkdir(exist_ok=True)
    if ctx.root in (HERE / "raw", HERE / "raw_smoke") and not ctx.no_gate:
        (HERE / "gate" / ("stage_A_gate_smoke.json" if cfg["smoke"] else "stage_A_gate.json")).write_text(json.dumps(gate, indent=1, default=str), encoding="utf-8")
    print(f"\n## STAGE A GATE: {decision} {reasons}")
    return gate


# --------------------------------------------------------------------------- Stage B

def section_step3(ctx):
    print("\n## Step 3 nuisance attribution (raw/B/step3; references rebuilt here, pairwise leave-two-out)")
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / "B" / "step3"
    jobs = load_jobs(d)
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    I.check(sorted(jobs) == sorted(f"{s}_ses-01" for s in f1), "step3: missing jobs")
    check_inputs(ctx, {k: (dict(m, ses="ses-01"), a) for k, (m, a) in jobs.items()}, "step3")
    for name, (meta, a) in jobs.items():
        check_job_integrity(I, f"step3/{name}", meta, a, d / f"{name}.npz", ctx.cur, ctx.input_hash)
    RI = cfg["stored_region_index"]
    sch = [f"w{w:g}_{h}" for w in cfg["attribution"]["widths"] for h in ("zero", "half")]
    arms = cfg["primary_arms"]
    results = {}
    for r in cfg["regions"]:
        sel = {s: jobs[f"{s}_ses-01"][1]["region"] == RI[r] for s in f1}
        ordinary = {a_: [np.median(jobs[f"{s}_ses-01"][1][f"{a_}_means"][sel[s], 0]) for s in f1] for a_ in arms + ["A8_all"]}
        print(f"\n{r}: ordinary A1/A2 opposite {opp(ordinary['A1_D19'], ordinary['A2_D49'])}")
        a8 = {a_: [np.median(jobs[f"{s}_ses-01"][1][f"a8weights_{a_}"][sel[s]]) for s in f1] for a_ in arms}
        print(f"  A8-weight check (own A8 geometry weights x arm conditional rates): opposite {opp(a8['A1_D19'], a8['A2_D49'])}")
        pf = {a_: [np.median(jobs[f"{s}_ses-01"][1][f"priorfrozen_{a_}"][sel[s]]) for s in f1] for a_ in arms}
        print(f"  adverse control, full geometry freezing at the prior geometry marginal (RDR §2): opposite "
              f"{opp(pf['A1_D19'], pf['A2_D49'])}")
        results[(r, "a8weights")], results[(r, "priorfrozen")] = opp(a8["A1_D19"], a8["A2_D49"]), opp(pf["A1_D19"], pf["A2_D49"])
        for sname in sch:
            P = {(s, a_): np.exp(jobs[f"{s}_ses-01"][1][f"{a_}_{sname}_logP"][sel[s]].astype(float)) for s in f1 for a_ in arms + ["A8_all"]}
            M = {(s, a_): jobs[f"{s}_ses-01"][1][f"{a_}_{sname}_M"][sel[s]].astype(float) for s in f1 for a_ in arms + ["A8_all"]}
            V = {(s, a_): jobs[f"{s}_ses-01"][1][f"{a_}_{sname}_V"][sel[s]].astype(float) for s in f1 for a_ in arms}
            a8w = {a_: [np.median((P[(s, "A8_all")] * M[(s, a_)]).sum(1)) for s in f1] for a_ in arms}
            ovl = np.median(np.concatenate([np.minimum(P[(s, "A1_D19")], P[(s, "A2_D49")]).sum(1) for s in f1]))
            drift = np.median(np.concatenate([(0.5 * (P[(s, "A1_D19")] + P[(s, "A2_D49")]) *
                                               np.abs(V[(s, "A1_D19")] - V[(s, "A2_D49")])).sum(1) for s in f1]))
            occ = np.median(np.concatenate([(P[(s, a_)] > 0.01).sum(1) for s in f1 for a_ in arms]))
            line = f"  {sname:10s} A8 band weights opposite {opp(a8w['A1_D19'], a8w['A2_D49'])} | A1-A2 band overlap {ovl:.3f} " \
                   f"drift {drift:.4f} occupancy {occ:.0f}"
            print(line)
            for cut in cfg["step3"]["support_cutoffs"]:
                for treat in cfg["step3"]["unsupported_treatments"]:
                    k1, k2, um = cross_arm_reference_scores(P, M, f1, arms, cut, treat)
                    o = opp_pairwise(k1, k2, f1)
                    results[(r, sname, cut, treat)] = (o, um)
                    print(f"    cutoff {cut:<6g} {treat:22s} cross-arm reference opposite {o}/91, median unsupported mass {um:.4f}")
    prim = [results[("cortical_GM", s, c, t)][0] for s in sch for c in cfg["step3"]["support_cutoffs"]
            for t in cfg["step3"]["unsupported_treatments"]]
    pkey = ("cortical_GM", sch[0], cfg["step3"]["primary_cutoff"], cfg["step3"]["primary_treatment"])
    unstable = (max(prim) - min(prim) > cfg["gate"]["step3_unstable_range"] or
                results[pkey][1] > cfg["gate"]["step3_unsupported_max"])
    print(f"\ncortex primary {pkey[1:]}: {results[pkey][0]}/91 opposite; range over all bins/cutoffs/treatments "
          f"{min(prim)}-{max(prim)} -> attribution {'UNSTABLE' if unstable else 'stable'}")
    return dict(results=results, unstable=unstable)


def build_reference(P, M, pool, heldout, arms):
    """Cross-arm reference from the pool, refusing any contribution of a held-out participant (any visit)."""
    contributors = [(s, a) for (s, a) in pool if a in arms]
    bad = [c for c in contributors if c[0].split("@")[0] in heldout]
    if bad:
        raise AssertionError(f"held-out participant contributes to the reference: {bad}")
    mass = sum(P[c].sum(0) / len(P[c]) for c in contributors) / len(contributors)
    num = sum((P[c] * M[c]).sum(0) / len(P[c]) for c in contributors) / len(contributors)
    mu = np.divide(num, mass * 1.0, out=np.zeros_like(num), where=mass > 0)
    share = mass / mass.sum()
    return mu, share, contributors


def cross_arm_reference_scores(P, M, f1, arms, cut, treat):
    """Pairwise: for each pair (i, j) the reference uses the other 12 participants only."""
    k1, k2, um = {}, {}, []
    for i, j in combinations(range(len(f1)), 2):
        held = {f1[i], f1[j]}
        pool = [(s, a) for s in f1 if s not in held for a in arms]
        mu, share, contrib = build_reference(P, M, pool, held, arms)
        assert not any(c[0] in held for c in contrib)
        sup = share >= cut
        for idx, s in ((i, f1[i]), (j, f1[j])):
            for a_, store in zip(arms, (k1, k2)):
                p, m = P[(s, a_)], M[(s, a_)]
                if treat == "retain_own":
                    k = (p * np.where(sup[None, :], mu[None, :], m)).sum(1)
                else:
                    ps = p * sup[None, :]
                    k = (ps * mu[None, :]).sum(1) / np.maximum(ps.sum(1), 1e-300)
                store[(i, j, s)] = float(np.median(k))
                um.append(float(np.median((p * ~sup[None, :]).sum(1))))
    return k1, k2, float(np.median(um))


def opp_pairwise(k1, k2, f1):
    n = 0
    for i, j in combinations(range(len(f1)), 2):
        d1 = k1[(i, j, f1[i])] - k1[(i, j, f1[j])]
        d2 = k2[(i, j, f1[i])] - k2[(i, j, f1[j])]
        n += int(d1 * d2 < 0)
    return n


def section_variants(ctx, rp, ctlA, ctlB, v4_class1):
    print("\n## Step 4 estimation variants (cortex, work prefix)")
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / "B" / "variants"
    jobs = load_jobs(d)
    scans = subs(cfg["first_visits"], "ses-01") + subs(cfg["repeats"], "ses-02")
    want = [f"{s}_{ses}_{a}" for s, ses in scans for a in cfg["primary_arms"]]
    I.check(sorted(jobs) == sorted(want), f"variants: missing {sorted(set(want) - set(jobs))}")
    check_inputs(ctx, jobs, "variants")
    names = cfg["variants"]["class1"] + cfg["variants"]["class2"]
    med, nonpos = {}, []
    for name, (meta, a) in jobs.items():
        check_job_integrity(I, f"variants/{name}", meta, a, d / f"{name}.npz", ctx.cur, ctx.input_hash)
        rj = rp["jobs"][f"{meta['sub']}_{meta['ses']}_{meta['arm']}"][1]
        loc = {v: i for i, v in enumerate(rj["ras_idx"])}
        ix = np.array([loc[v] for v in a["ras_idx"]])
        I.check(np.abs(a["V0_baseline"][:, 0] - rj["replay"][ix, 0]).max() <= 1e-9, f"variants/{name}: V0 != replay")
        exp_names = [n for n in names if not (n.startswith("V4") and meta["ses"] != "ses-01")]
        I.check(meta["variants"] == exp_names, f"variants/{name}: variant list")
        for n in exp_names:
            med[(meta["sub"], meta["ses"], meta["arm"], n)] = float(np.median(a[n][:, 0]))
        nonpos.append(float(np.mean(a["signal"].min(1) <= 0)))
    print(f"cortical voxels with a non-positive shell signal (V2/V3 free-S0 amplitude exclusion can apply): median "
          f"{np.median(nonpos):.4f}, max {np.max(nonpos):.4f} of voxels per scan-arm")
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    rep = [s for s, _ in subs(cfg["repeats"], "ses-02")]
    out = {}
    v0c = {arm: ctlA[(arm, "V0_baseline")] for arm in cfg["primary_arms"]}
    for n in names:
        x = [med[(s, "ses-01", "A1_D19", n)] for s in f1]
        y = [med[(s, "ses-01", "A2_D49", n)] for s in f1]
        o = opp(x, y)
        rho = spearmanr(x, y).statistic
        lo_, hi_, npair = loo_opp(x, y)
        line = f"{n:32s} first-visit opposite {o} (leave-one-person-out {lo_}-{hi_}/{npair}), Spearman {rho:+.3f}"
        if not n.startswith("V4"):
            for arm in cfg["primary_arms"]:
                sh, sw, m = repeat_stats([med[(s, "ses-01", arm, n)] for s in rep], [med[(s, "ses-02", arm, n)] for s in rep])
                line += f" | {arm[:2]} shift {sh:+.2f} s_w {sw:.2f} margin {m:.2f}"
        c = {arm: (v0c[arm] if n == "V0_baseline" else ctlB.get((arm, n))) for arm in cfg["primary_arms"]}
        I.check(all(c.values()), f"variants: synthetic controls missing for {n}")
        G = cfg["gate"]
        rec = {a_: (c[a_]["r_up"] + c[a_]["r_down"]) / 2 for a_ in c if c[a_]}
        slope = {a_: (c[a_]["r_slope"] + c[a_]["r_slope_down"]) / 2 for a_ in c if c[a_]}
        fg = {a_: max(c[a_]["r_fg_random"], c[a_]["r_fg_shift"]) for a_ in c if c[a_]}
        removes = o[0] <= G["redirect_max_opposite"]
        improves = False
        if len(rec) == 2:
            gains = []
            for a_ in rec:
                r0 = (v0c[a_]["r_up"] + v0c[a_]["r_down"]) / 2
                s0_ = (v0c[a_]["r_slope"] + v0c[a_]["r_slope_down"]) / 2
                if r0 >= G["recovery_ceiling"]:      # sign recovery at ceiling: judge the attenuation slope instead
                    gains.append(slope[a_] >= (1 + G["slope_gain"]) * s0_ and rec[a_] >= r0 - G["false_gap_increase"])
                else:
                    gains.append(rec[a_] - r0 >= G["recovery_gain"])
            improves = all(gains)
        no_fp = len(fg) == 2 and all(fg[a_] - max(v0c[a_]["r_fg_random"], v0c[a_]["r_fg_shift"]) <= G["false_gap_increase"]
                                     for a_ in fg)
        cls = "Class 1" if (n in cfg["variants"]["class1"] and (n != "V4_magnitude_rician" or v4_class1)) else "Class 2"
        print(line + f"\n    region-level controls: recovery {', '.join(f'{a[:2]} {v:.3f}' for a, v in rec.items())}; slope "
              f"{', '.join(f'{a[:2]} {v:.3f}' for a, v in slope.items())}; false gaps "
              f"{', '.join(f'{a[:2]} {v:.3f}' for a, v in fg.items())} | removes inversion {removes}, improves "
              f"recovery {improves}, no extra false gaps {no_fp} [{cls}]")
        acq = len(rec) == 2 and all(rec[a_] >= 0.80 and c[a_]["r_fg_shift"] <= 0.05 for a_ in rec)
        print(f"    acquisition comparison justified by this estimator's controls (recovery >= 0.80 and geometry-shift "
              f"false gaps <= 0.05, both arms): {acq}")
        out[n] = dict(opposite=o, removes=removes, improves=improves, no_fp=no_fp, cls=cls, acq=acq)
    return out


def section_snr(ctx, nz, rp):
    """Class 2, descriptive: baseline SNR (cortical S0 / thermal sigma) against the A1-A2 cortical difference."""
    cfg = ctx.cfg
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    snr = [float(nz["jobs"][f"{s}_ses-01"][1]["s0_cortex_median"] / nz["jobs"][f"{s}_ses-01"][1]["sigma_abs"]) for s in f1]
    d = [rp["med"][(s, "ses-01", "A1_D19", "cortical_GM")] - rp["med"][(s, "ses-01", "A2_D49", "cortical_GM")] for s in f1]
    print("\n## Baseline SNR vs A1-A2 cortical difference (Class 2, descriptive; head position/motion metadata unavailable)")
    for s, a, b in zip(f1, snr, d):
        print(f"  {s} SNR(b0, cortex) {a:6.1f}   A1-A2 median {b:+.3f} s^-1")
    print(f"  Spearman {spearmanr(snr, d).statistic:+.3f} (n = {len(f1)})")


def section_erosion(ctx):
    print("\n## Mask erosion (stored full-mask fits; no refit)")
    cfg, I = ctx.cfg, ctx.I
    d = ctx.root / "B" / "erosion"
    jobs = load_jobs(d)
    scans = subs(cfg["first_visits"], "ses-01") + subs(cfg["repeats"], "ses-02")
    I.check(sorted(jobs) == sorted(f"{s}_{ses}" for s, ses in scans), "erosion: missing jobs")
    RI = cfg["stored_region_index"]
    f1 = [s for s, _ in subs(cfg["first_visits"], "ses-01")]
    check_inputs(ctx, jobs, "erosion")
    for name, (meta, a) in jobs.items():
        check_job_integrity(I, f"erosion/{name}", meta, a, d / f"{name}.npz", ctx.cur, ctx.input_hash, fitting=False)
        st = ctx.stored(meta["sub"], meta["ses"], "A1_D19")
        I.check(np.array_equal(st["ras_idx"], a["ras_idx"]) and np.array_equal(st["region"], a["region"]),
                f"erosion/{name}: voxel identity")
    for r in cfg["regions"]:
        for lev in [0] + cfg["erosion_levels"]:
            meds, ret, sel_b0, sel_vi = {}, [], [], []
            for s in f1:
                a = jobs[f"{s}_ses-01"][1]
                reg = a["region"] == RI[r]
                keep = reg & (a["depth"] >= lev)
                ret.append(keep.sum() / reg.sum())
                for arm in cfg["primary_arms"]:
                    st = ctx.stored(s, "ses-01", arm)
                    meds[(s, arm)] = float(np.median(st["mean_kio"][keep])) if keep.any() else float("nan")
                    if arm == "A1_D19" and lev and keep.any() and (reg & ~keep).any():
                        sel_b0.append(np.median(a["b0"][keep]) / np.median(a["b0"][reg & ~keep]))
                        sel_vi.append(np.median(st["mean_vi"][keep]) - np.median(st["mean_vi"][reg & ~keep]))
            x = [meds[(s, "A1_D19")] for s in f1]
            y = [meds[(s, "A2_D49")] for s in f1]
            o = opp(x, y) if np.all(np.isfinite(x + y)) else "n/a (empty)"
            klass = "" if lev == 0 else (" [Class 1]" if np.median(ret) >= 0.25 else " [Class 2: retention < 25 %]")
            print(f"  {r:18s} erosion {lev}{klass}: retained median {np.median(ret):.3f} (min {np.min(ret):.3f}); opposite {o}"
                  + (f"; retained/removed b0 ratio {np.median(sel_b0):.3f}, v_i retained - removed {np.median(sel_vi):+.3f}"
                     if sel_b0 else ""))


def stage_B(ctx):
    cfg, I = ctx.cfg, ctx.I
    gp = HERE / "gate" / ("stage_A_gate_smoke.json" if cfg["smoke"] else "stage_A_gate.json")
    gate = json.loads(gp.read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for p in sorted((ctx.root / "A").rglob("*.json")):
        h.update(p.read_bytes())
    I.check(gate["stage_A_outputs_sha256"] == h.hexdigest(), "Stage A outputs changed after the gate was written")
    I.check(gate["decision"] == "CONTINUE" or cfg["smoke"], f"Stage B outputs exist but the gate said {gate['decision']}")
    print(f"Stage A gate: {gate['decision']} (mechanism {gate['mechanism']})")
    nz = section_noise(ctx)
    rp = section_replay(ctx)
    smp = section_sampling(ctx, rp)
    ivs_all = cfg["interventions"]["stage_A"] + cfg["interventions"]["stage_B_extra"]
    ctl_regions = tuple(r for r in cfg["regions"] if r != "cortical_GM")
    pc = section_perturb(ctx, rp, smp, "perturb_cortex", "B", cfg["interventions"]["stage_B_extra"])
    attribution_table(ctx, pc, cfg["interventions"]["stage_B_extra"], subs(cfg["first_visits"], "ses-01"))
    section_perturb(ctx, rp, smp, "perturb_controls", "B", ivs_all, ctl_regions)
    section_perturb(ctx, rp, smp, "perturb_repeat", "B", ivs_all, tuple(cfg["regions"]), subs(cfg["repeats"], "ses-02"))
    s3 = section_step3(ctx)
    ctlA = section_controls(ctx, "A", "controlsA", ["rdr2", "V0_baseline", "V0_baseline@temporal"])
    others = [n for n in cfg["variants"]["class1"] + cfg["variants"]["class2"] if n != "V0_baseline"]
    ctlB = section_controls(ctx, "B", "controlsB", others)
    var = section_variants(ctx, rp, ctlA, ctlB, nz["v4_class1"])
    section_snr(ctx, nz, rp)
    section_erosion(ctx)
    print(f"\n## Step 3 attribution {'UNSTABLE' if s3['unstable'] else 'stable'}; Stage A mechanism {gate['mechanism']}")
    for n, v in var.items():
        if v["removes"] and v["improves"] and v["no_fp"]:
            print(f"RDR line 170 branch 1 {'candidate' if v['cls'] == 'Class 1' else '(Class 2, not decisive)'}: {n}")
    print("Step 3 unstable or Stage A mechanism not SURVIVES -> record RDR line 170 'retract that mechanism':",
          s3["unstable"] or gate["mechanism"] != "SURVIVES")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--smoke", action="store_true", help="verify raw_smoke/ against config/smoke_config.json")
    ap.add_argument("--root", help="alternative output root (tests only; no gate file is written)")
    ap.add_argument("--no-gate", action="store_true",
                    help="read-only audit re-run: compute and print the Stage A gate but do not write gate/*.json")
    a = ap.parse_args()
    global CONFIG
    if a.smoke:
        CONFIG = HERE / "config" / "smoke_config.json"
    a.root = a.root or str(HERE / ("raw_smoke" if a.smoke else "raw"))
    ctx = Ctx(a.stage, Path(a.root).resolve())
    ctx.no_gate = a.no_gate
    print(f"# verify_cdmd_audit_v2 stage {a.stage} ({a.root})")
    for k, v in ctx.cur.items():
        print(f"{k}: {v}")
    (stage_A if a.stage == "A" else stage_B)(ctx)
    print(f"\nINTEGRITY: {'PASS' if not ctx.I.failures else f'FAIL ({len(ctx.I.failures)})'}")
    sys.exit(1 if ctx.I.failures else 0)


if __name__ == "__main__":
    main()
