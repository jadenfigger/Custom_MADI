"""Staged runner for the CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1-4).

Run from the repo root with PYTHONDONTWRITEBYTECODE=1:
  python analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py --stage A [--smoke]
  python analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py --stage B [--smoke]
Stage B refuses to start unless gate/stage_A_gate.json (written by the verifier) says CONTINUE and still matches
the Stage A outputs on disk. Every job writes raw/<stage>/<part>/<key>.npz + .json with full provenance; an existing
output is reused only if its provenance equals the current one (otherwise the run stops). No retries.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
if "--smoke" in sys.argv:
    import os
    os.environ["CDMD_AUDIT_CONFIG"] = str(HERE / "config" / "smoke_config.json")
sys.path.insert(0, str(HERE / "src"))
import core  # noqa: E402
import attribution as AT  # noqa: E402
import variants as VA  # noqa: E402
import controls as CO  # noqa: E402

CFG = core.cfg()
T0 = time.time()


def peak_mb():
    mi = psutil.Process().memory_info()
    return float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 20


# --------------------------------------------------------------------------- interventions

def intervention(name: str, fit_triples):
    if name == "reference":
        return lambda m: m
    b = np.array([t[2] for t in fit_triples])
    tag, op = name.split("_", 1)
    kind = "add" if op.startswith("add") else "frac"
    val = float(op[len(kind):])
    if tag == "baseline":
        assert kind == "frac"
        return lambda m: m / (1.0 + val)
    if tag == "all":
        assert kind == "add"
        return lambda m: m + val
    j = {"hiB": int(np.argmax(b)), "s0": 0, "s1": 1}[tag]
    e = (np.arange(len(b)) == j).astype(float)
    return (lambda m: m + val * e) if kind == "add" else (lambda m: m * (1.0 + val * e))


# --------------------------------------------------------------------------- jobs

def meta_common(prov, guard, **kw):
    return dict(provenance=prov, trust_floor_guard=dict(guard), wall_s=time.time() - kw.pop("_t0"),
                peak_mem_mb=peak_mb(), **kw)


def job_replay(out, sub, ses, arm, regions, n_take, cache):
    stem = out / f"{sub}_{ses}_{arm}"
    _lib, meta = core.library()
    t0 = time.time()
    ras, region = core.select_voxels(sub, ses, regions, n_take)
    with core.trust_floor_guard() as guard:
        data = core.load_scan_arm(sub, ses, arm, meta["b_values"])
        prov = core.provenance(data["inputs"] | {"stored_fit": core.stored_fit_path(sub, ses, arm)})
        if core.job_done(stem, prov):
            return None
        cand = cache.setdefault(tuple(data["fit_triples"]), core.Candidates(data["fit_triples"]))
        rows = core.rows_for(data, ras)
        rep = core.fit(data["measured"][rows], cand)["means"]
    st = core.stored_fit(sub, ses, arm)
    loc = {v: i for i, v in enumerate(st["ras_idx"])}
    sp = np.array([loc[v] for v in ras])
    stored = np.c_[st["mean_kio"][sp], st["mean_rho"][sp], st["mean_V"][sp], st["mean_vi"][sp]]
    core.write_job(stem, dict(ras_idx=ras, region=region, stored_region=st["region"][sp], replay=rep, stored=stored,
                              signal=data["measured"][rows], s0=data["s0"][rows]),
                   meta_common(prov, guard, _t0=t0, sub=sub, ses=ses, arm=arm, n_vox=len(ras),
                               fit_triples=data["fit_triples"], n_candidates=cand.n,
                               expected_candidates=core.expected_candidate_count(),
                               shell_counts={D: core.shell_counts(sub, ses, D) for D in CFG["arms"][arm]}))
    return stem


def job_perturb(out, sub, ses, arm, regions, n_take, ivs, attr_region, cache):
    """Reference + interventions; geometry-level attribution for voxels of attr_region (None = none)."""
    stem = out / f"{sub}_{ses}_{arm}"
    _lib, meta = core.library()
    t0 = time.time()
    ras, region = core.select_voxels(sub, ses, regions, n_take)
    with core.trust_floor_guard() as guard:
        data = core.load_scan_arm(sub, ses, arm, meta["b_values"])
        prov = core.provenance(data["inputs"])
        if core.job_done(stem, prov):
            return None
        cand = cache.setdefault(tuple(data["fit_triples"]), core.Candidates(data["fit_triples"]))
        m0 = data["measured"][core.rows_for(data, ras)]
        states = ["reference"] + list(ivs)
        ai = np.flatnonzero(region == CFG["stored_region_index"][attr_region]) if attr_region else np.array([], int)
        nv = CFG["attribution"]["verification_voxels"]
        sch = AT.schemes(CFG)
        idx = [AT.band_index(cand.geom_vi, s["width"], s["offset"])[0] for s in sch]
        means = np.empty((len(ras), len(states), 4))
        cf = np.empty((len(ai), len(sch), len(ivs), 8))
        ovl = np.empty((len(ai), len(sch), len(ivs)))
        drift = np.empty((len(ai), len(sch), len(ivs)))
        ver_lp = np.empty((len(states), min(nv, len(ai)), cand.G))
        ver_mu = np.empty_like(ver_lp)
        ref_geo, ref_bands = None, None
        other = np.setdiff1d(np.arange(len(ras)), ai)
        for si, name in enumerate(states):
            mi = intervention(name, data["fit_triples"])(m0)
            if len(other):
                means[other, si] = core.fit(mi[other], cand)["means"]
            if len(ai):
                g = core.fit(mi[ai], cand, geom=True)
                means[ai, si] = g["means"]
                chk = core.fit(mi[ai[:nv]], cand)["means"]
                if np.abs(g["means"][:nv] - chk).max() > 1e-10:
                    raise RuntimeError("geometry-level and plain posterior disagree")
                ver_lp[si], ver_mu[si] = g["logp_g"][:nv], g["mu_g"][:nv]
                bands = [AT.band_stats(g["logp_g"], g["mu_g"], cand.geom_vi, ix) for ix in idx]
                if si == 0:
                    ref_geo, ref_bands = (g["logp_g"], g["mu_g"]), bands
                else:
                    for k, ix in enumerate(idx):
                        cf[:, k, si - 1] = AT.counterfactuals(ref_geo, (g["logp_g"], g["mu_g"]), ix)
                        P0, P1 = np.exp(ref_bands[k][0]), np.exp(bands[k][0])
                        ovl[:, k, si - 1] = np.minimum(P0, P1).sum(1)
                        drift[:, k, si - 1] = (0.5 * (P0 + P1) * np.abs(bands[k][2] - ref_bands[k][2])).sum(1)
    arrays = dict(ras_idx=ras, region=region, signal=m0, means=means, states=np.array(states))
    if len(ai):
        occ = np.stack([(np.exp(b[0]) > 0.01).sum(1) for b in ref_bands], 1)
        arrays.update(attr_pos=ai, cf=cf, overlap=ovl, drift=drift, ref_occupancy=occ, ver_logp=ver_lp,
                      ver_mu=ver_mu, geom_vi=cand.geom_vi, kgrid=cand.kgrid,
                      band_idx=np.stack(idx), schemes=np.array([s["name"] for s in sch]))
    core.write_job(stem, arrays, meta_common(prov, guard, _t0=t0, sub=sub, ses=ses, arm=arm, n_vox=len(ras),
                                             fit_triples=data["fit_triples"], n_candidates=cand.n,
                                             expected_candidates=core.expected_candidate_count(),
                                             states=states, attr_region=attr_region))
    return stem


def job_step3(out, sub, regions, n_take, cache):
    """A1, A2 and A8 band statistics per scheme (first visit) and the node-level frozen-geometry adverse control."""
    stem = out / f"{sub}_ses-01"
    _lib, meta = core.library()
    t0 = time.time()
    ras, region = core.select_voxels(sub, "ses-01", regions, n_take)
    sch = AT.schemes(CFG)
    arrays, inputs, geo = dict(ras_idx=ras, region=region, schemes=np.array([s["name"] for s in sch])), {}, {}
    with core.trust_floor_guard() as guard:
        datas = {a: core.load_scan_arm(sub, "ses-01", a, meta["b_values"]) for a in ("A1_D19", "A2_D49", "A8_all")}
        for d in datas.values():
            inputs.update(d["inputs"])
        prov = core.provenance(inputs)
        if core.job_done(stem, prov):
            return None
        gv = None
        for a, d in datas.items():
            cand = cache.setdefault(tuple(d["fit_triples"]), core.Candidates(d["fit_triples"]))
            if gv is None:
                gv = cand.geom_vi
            elif not np.array_equal(gv, cand.geom_vi):
                raise RuntimeError("geometry order differs between arms")
            g = core.fit(d["measured"][core.rows_for(d, ras)], cand, geom=True)
            geo[a] = g
            arrays[f"{a}_means"] = g["means"]
            for s in sch:
                ix, edges = AT.band_index(gv, s["width"], s["offset"])
                lP, M, V = AT.band_stats(g["logp_g"], g["mu_g"], gv, ix)
                arrays[f"{a}_{s['name']}_logP"] = lP.astype(np.float32)
                arrays[f"{a}_{s['name']}_M"], arrays[f"{a}_{s['name']}_V"] = M.astype(np.float32), V.astype(np.float32)
                arrays[f"edges_{s['name']}"] = edges
        # A8-weight check (RDR §4.1 step 3): each voxel's own A8 geometry weights x the arm's conditional rates
        pA8 = np.exp(geo["A8_all"]["logp_g"])
        for a in ("A1_D19", "A2_D49"):
            arrays[f"a8weights_{a}"] = (pA8 * geo[a]["mu_g"]).sum(1)
        # adverse control (RDR §2 / §6 row 2): full geometry freezing at the quadrature prior's geometry marginal
        c1 = cache[tuple(datas["A1_D19"]["fit_triples"])]
        qg = np.asarray(c1.q, float).reshape(c1.G, c1.nk).sum(1)
        qg = qg / qg.sum()
        arrays["prior_geometry_marginal"] = qg
        for a in ("A1_D19", "A2_D49"):
            arrays[f"priorfrozen_{a}"] = geo[a]["mu_g"] @ qg
    core.write_job(stem, arrays, meta_common(prov, guard, _t0=t0, sub=sub, n_vox=len(ras),
                                             n_candidates={a: len(cache[tuple(d["fit_triples"])].k)
                                                           for a, d in datas.items()},
                                             expected_candidates=core.expected_candidate_count()))
    return stem


def job_variants(out, sub, ses, arm, n_take, names, cache):
    stem = out / f"{sub}_{ses}_{arm}"
    _lib, meta = core.library()
    t0 = time.time()
    ras, region = core.select_voxels(sub, ses, ["cortical_GM"], n_take)
    mag = any(n.startswith("V4") for n in names)
    with core.trust_floor_guard() as guard:
        data = core.load_scan_arm(sub, ses, arm, meta["b_values"])
        inputs = dict(data["inputs"])
        dmag = core.load_scan_arm(sub, ses, arm, meta["b_values"], part="mag") if mag else None
        if dmag:
            inputs.update(dmag["inputs"])
            if dmag["fit_triples"] != data["fit_triples"]:
                raise RuntimeError("magnitude and real fit_triples differ")
        noise_npz = core.RAW_ROOT / "A" / "noise" / f"{sub}_{ses}.npz"
        prov = core.provenance(inputs | {"sigma_summary": core.REPO / CFG["calibration"]["sigma_summary"],
                                         "noise": noise_npz})
        if core.job_done(stem, prov):
            return None
        cand = cache.setdefault(tuple(data["fit_triples"]), core.Candidates(data["fit_triples"]))
        rows = core.rows_for(data, ras)
        m, s0 = data["measured"][rows], data["s0"][rows]
        cal = VA.calibration(sub, ses, arm, "real")
        calm = VA.calibration(sub, ses, arm, "mag") if mag else None
        arrays = dict(ras_idx=ras, region=region, signal=m, s0=s0)
        timing = {}
        for n in names:
            t1 = time.time()
            if n.startswith("V4"):
                if not np.array_equal(core.rows_for(dmag, ras), rows):
                    raise RuntimeError("magnitude rows differ from real rows")
                arrays["signal_mag"], arrays["s0_mag"] = dmag["measured"][rows], dmag["s0"][rows]
                arrays[n] = VA.run_variant(n, dmag["measured"][rows], cand, calm, dmag["s0"][rows])
            else:
                arrays[n] = VA.run_variant(n, m, cand, cal, s0)
            timing[n] = time.time() - t1
    core.write_job(stem, arrays, meta_common(prov, guard, _t0=t0, sub=sub, ses=ses, arm=arm, n_vox=len(ras),
                                             variants=list(names), calibration=cal, calibration_mag=calm,
                                             a_bounds=VA.bounded_bounds(cal), timing=timing,
                                             fit_triples=data["fit_triples"], n_candidates=cand.n,
                                             expected_candidates=core.expected_candidate_count()))
    return stem


def job_controls(out, tag, names, R, csf, limit=None):
    """names: variant names (fitted on data generated with that variant's family at thermal noise), 'rdr2', and
    'V0_baseline@temporal' (V0 at the temporal-sigma upper-bracket noise level)."""
    stem = out / tag
    t0 = time.time()
    with core.trust_floor_guard() as guard:
        noise = {f"noise_{s}_{ses}": core.RAW_ROOT / "A" / "noise" / f"{s}_{ses}.npz" for s, ses in core.scans("first")}
        prov = core.provenance({"original_library": core.REPO / CFG["controls"]["original_library"],
                                "sigma_summary": core.REPO / CFG["calibration"]["sigma_summary"]} | noise)
        if core.job_done(stem, prov):
            return None
        arrays, cals = {}, {}
        rates, seed = CFG["controls"]["rates"], CFG["controls"]["seed"]
        for arm in CFG["primary_arms"]:
            cand = core.Candidates(CO.ARM_TRIPLES[arm])
            if limit:
                cand = _limit(cand, limit)
            arrays[f"{arm}_geom_vi"] = cand.geom_vi
            if "rdr2" in names:
                rep = CO.rdr2_reproduction(arm)
                for k, v in rep.items():
                    if k != "n_geometries":
                        arrays[f"{arm}_rdr2_{k}"] = v["step"]
            for n in [x for x in names if x != "rdr2"]:
                vname, _, level = n.partition("@")
                fam = "magnitude" if vname.startswith("V4") else "real"
                cal = CO.cohort_calibration(arm, "mag" if fam == "magnitude" else "real", level or "thermal")
                cals[f"{arm}_{n}"] = cal
                X = CO.generate(arm, cand, rates, R, seed, fam, cal).reshape(-1, 3)
                K = VA.run_variant(vname, X, cand, cal, np.ones(len(X)))[:, 0]
                arrays[f"{arm}_{n}"] = K.reshape(cand.G, len(rates), R)
            if csf:
                cal = CO.cohort_calibration(arm, "real")
                fw = CO.free_water_signal(arm)
                arrays[f"{arm}_free_water_signal"] = fw
                for f in CFG["controls"]["csf_fractions"]:
                    X = CO.generate(arm, cand, rates, R, seed + 1, "real", cal, f_csf=f, s_fw=fw)
                    arrays[f"{arm}_csf{f:g}"] = core.fit(X.reshape(-1, 3), cand)["means"][:, 0].reshape(X.shape[:3])
    core.write_job(stem, arrays, meta_common(prov, guard, _t0=t0, names=list(names), R=R, csf=csf,
                                             calibrations=cals, limit=limit))
    return stem


def _limit(cand, n):
    import copy
    import torch
    c = copy.copy(cand)
    keep = np.arange(n * cand.nk)
    for a in ("L", "k", "rho", "V", "q", "vi", "P"):
        setattr(c, a, getattr(cand, a)[keep])
    c.G, c.n, c.kgrid, c.geom_vi = n, len(keep), cand.kgrid[:n], cand.geom_vi[:n]
    c.t_L = torch.from_numpy(c.L)
    c.t_L2 = (c.t_L ** 2).sum(1)
    c.t_logq = torch.log(torch.from_numpy(c.q))
    c.t_P, c.t_kgrid = torch.from_numpy(c.P), torch.from_numpy(c.kgrid)
    return c


def job_erosion(out, sub, ses):
    """Erosion depth (0, 1, 2 = survives that many 6-connected erosions of its region's inclusion mask) of every
    stored-fit voxel, plus its b=0 intensity, for retention and spatial-selection reporting (no refit)."""
    import common as C
    from scipy import ndimage
    stem = out / f"{sub}_{ses}"
    t0 = time.time()
    mask_path, seg_path = C.seg_files(sub, ses, "real")
    prov = core.provenance({"mask": mask_path, "seg": seg_path,
                            "stored_A1": core.stored_fit_path(sub, ses, "A1_D19")})
    if core.job_done(stem, prov):
        return None
    geom = C.get_geom(sub, ses, "real")
    st = core.stored_fit(sub, ses, "A1_D19")
    depth = np.zeros(len(st["ras_idx"]), np.int8)
    for name, ri in CFG["stored_region_index"].items():
        k = list(C.REGIONS).index(name) + 1
        reg = geom.regid == k
        pos = np.flatnonzero(st["region"] == ri)
        if not np.all(reg.ravel()[st["ras_idx"][pos]]):
            raise RuntimeError(f"{name}: stored voxels outside the recomputed inclusion mask")
        cur = reg
        for lev in CFG["erosion_levels"]:
            cur = ndimage.binary_erosion(cur)
            depth[pos[cur.ravel()[st["ras_idx"][pos]]]] = lev
    core.write_job(stem, dict(ras_idx=st["ras_idx"], region=st["region"], depth=depth,
                              b0=geom.b0.ravel()[st["ras_idx"]]),
                   meta_common(prov, {"guard_active": False, "calls": 0, "note": "no fitting"}, _t0=t0,
                               sub=sub, ses=ses))
    return stem


def job_noise(out, sub, ses, jensen_n=None):
    """One gzip pass over the per-direction real-part source: thermal sigma from successive b=0 differences, checks
    of the stream against the prep-averaged b=0 and the sidecar temporal sigma, and (jensen_n voxels) the bound on
    the magnitude-averaging approximation for the A1/A2 shells."""
    import common as C
    import nibabel as nib
    stem = out / f"{sub}_{ses}"
    t0 = time.time()
    d = core.REPO / "data/subjects/cdmd" / sub / ses / "dwi"
    src = d / f"{sub}_{ses}_part-real_dwi.nii.gz"
    bval, dl = Path(str(src).replace(".nii.gz", ".bval")), Path(str(src).replace(".nii.gz", ".delta"))
    mask_path, _ = C.seg_files(sub, ses, "real")
    prep_b0 = C.prep_file(sub, ses, "real", 19)
    prov = core.provenance({"src": src, "bval": bval, "delta": dl, "mask": mask_path, "prep_b0": prep_b0,
                            "stored_A1": core.stored_fit_path(sub, ses, "A1_D19")})
    if core.job_done(stem, prov):
        return None
    img, mimg = nib.load(str(src)), nib.load(str(mask_path))
    if img.shape[:3] != mimg.shape or not np.allclose(img.affine, mimg.affine):
        raise RuntimeError("source grid differs from mask grid")
    shape3 = img.shape[:3]
    nat = np.arange(int(np.prod(shape3))).reshape(shape3)          # C-order native flat index
    nat_ras = np.rint(np.asanyarray(nib.as_closest_canonical(
        nib.Nifti1Image(nat.astype(np.float64), img.affine)).dataobj)).astype(np.int64).ravel()
    brain = np.flatnonzero(np.asanyarray(mimg.dataobj).ravel() > 0)  # C-order native indices
    st = core.stored_fit(sub, ses, "A1_D19")
    ctx = nat_ras[st["ras_idx"][st["region"] == 0]]
    jv = nat_ras[core.select_voxels(sub, ses, ["cortical_GM"], jensen_n)[0]] if jensen_n else np.array([], int)
    b = np.rint(np.loadtxt(bval)).astype(int)
    D = np.rint(np.loadtxt(dl)).astype(int)
    shells = sorted({(19, x) for x in (2400, 4750, 6000)} | {(49, x) for x in (2300, 4250, 6750)})
    is_b0 = b < 50
    want_dir = {i for i in range(len(b)) if (D[i], b[i]) in shells} if jensen_n else set()
    dt = img.get_data_dtype()
    nbytes = int(np.prod(shape3)) * dt.itemsize
    slope = img.dataobj.slope if np.isfinite(img.dataobj.slope) else 1.0
    inter = img.dataobj.inter if np.isfinite(img.dataobj.inter) else 0.0
    b0s, dirv = [], {}
    with gzip.open(src, "rb") as f:
        f.seek(int(img.dataobj.offset))
        for i in range(len(b)):
            buf = f.read(nbytes)
            if len(buf) != nbytes:
                raise RuntimeError("short read")
            if is_b0[i] or i in want_dir:
                v = np.frombuffer(buf, dt).reshape(shape3, order="F").ravel(order="C").astype(float) * slope + inter
                if is_b0[i]:
                    b0s.append(v[brain])
                if i in want_dir:
                    dirv[i] = v[jv]
    B = np.stack(b0s)                                              # (n_b0, brain voxels)
    s0 = B.mean(0)
    prep = np.asanyarray(nib.load(str(prep_b0)).dataobj[..., 0]).ravel(order="C")[brain]
    ok = prep > 50
    s0_err = float(np.max(np.abs(s0[ok] - prep[ok]) / prep[ok]))
    if s0_err > CFG["calibration"]["s0_check_rel"]:
        raise RuntimeError(f"streamed b=0 mean differs from prep b=0 (max rel {s0_err:.2e}): voxel mapping error")
    temporal = float(np.median(B[:, ok].std(0, ddof=1) / s0[ok]))
    side = core.prep_sidecar(sub, ses, 19)["b0_noise"]["sigma_b0_over_S0_median"]
    dif = (B[1:] - B[:-1]) / np.sqrt(2)
    mad = 1.4826 * np.median(np.abs(dif - np.median(dif, 1, keepdims=True)), 1)
    s0_full = np.zeros(int(np.prod(shape3)))
    s0_full[brain] = s0
    arrays = dict(sigma_abs=float(np.median(mad)), sigma_abs_pairs=mad, sigma_temporal_rel=temporal,
                  sigma_temporal_sidecar=float(side), s0_check_max_rel=s0_err,
                  s0_cortex_median=float(np.median(s0_full[ctx])))
    if jensen_n:
        sa = arrays["sigma_abs"]
        s0j = s0_full[jv]
        sr = sa / s0j
        arrays["jensen_ras"], arrays["jensen_s0"] = core.select_voxels(sub, ses, ["cortical_GM"], jensen_n)[0], s0j
        for (Dd, bb) in shells:
            r = np.stack([dirv[i] for i in range(len(b)) if D[i] == Dd and b[i] == bb], 1) / s0j[:, None]
            mean_r = r.mean(1)
            h = 1e-4
            r2 = (VA.rician_mean(mean_r + h, sr) - 2 * VA.rician_mean(mean_r, sr)
                  + VA.rician_mean(mean_r - h, sr)) / h ** 2
            var_nu = np.clip(r.var(1, ddof=1) - sr ** 2, 0, None)
            arrays[f"jensen_D{Dd}_b{bb}_n"] = np.array(r.shape[1])
            arrays[f"jensen_D{Dd}_b{bb}_second"] = 0.5 * r2 * var_nu
            arrays[f"jensen_D{Dd}_b{bb}_direct"] = VA.rician_mean(r, sr[:, None]).mean(1) - VA.rician_mean(mean_r, sr)
            arrays[f"jensen_D{Dd}_b{bb}_shell_noise"] = sr / np.sqrt(r.shape[1])
    core.write_job(stem, arrays, meta_common(prov, {"guard_active": False, "calls": 0, "note": "no fitting"},
                                             _t0=t0, sub=sub, ses=ses, n_b0=len(b0s)))
    return stem


# --------------------------------------------------------------------------- stages

def stage_A(raw, smoke):
    cache = {}
    iv = CFG["interventions"]["stage_A"]
    w = CFG["sampling"]["work_prefix"]
    jens = CFG["jensen"]["subjects"]
    for sub, ses in core.scans("all"):
        _log(job_noise(raw / "noise", sub, ses, w if (sub in jens and ses == "ses-01") else None))
    for sub, ses in core.scans("all"):
        for arm in CFG["primary_arms"]:
            _log(job_replay(raw / "replay", sub, ses, arm, CFG["regions"], CFG["replay_n"], cache))
    for sub, ses in core.scans("first"):
        for arm in CFG["primary_arms"]:
            _log(job_perturb(raw / "perturb", sub, ses, arm, ["cortical_GM"], w, iv, "cortical_GM", cache))
    for sub in CFG["sampling"]["validation_subjects"]:
        for arm in CFG["primary_arms"]:
            _log(job_perturb(raw / "validate", sub, "ses-01", arm, ["cortical_GM"], CFG["validate_n"],
                             CFG["interventions"]["validation_full_mask"], None, cache))
    for sub, ses in core.scans("first"):
        if sub in CFG["sampling"]["validation_subjects"]:
            continue  # their full-mask responses to every Stage A intervention are in validate/
        for arm in CFG["primary_arms"]:
            _log(job_perturb(raw / "fullmask", sub, ses, arm, ["cortical_GM"], CFG["validate_n"],
                             CFG["interventions"]["fullmask_all_first_visits"], None, cache))
    _log(job_controls(raw / "controls", "controlsA", ["rdr2", "V0_baseline", "V0_baseline@temporal"],
                      CFG["controls"]["replicates"], False, limit=CFG["control_limit"]))


def stage_B(raw, smoke):
    cache = {}
    ivs = CFG["interventions"]["stage_A"] + CFG["interventions"]["stage_B_extra"]
    w = CFG["sampling"]["work_prefix"]
    v1, v2 = CFG["variants"]["class1"], CFG["variants"]["class2"]
    others = [n for n in v1 + v2 if n != "V0_baseline"]
    extra = CFG["interventions"]["stage_B_extra"]
    controls_regions = [r for r in CFG["regions"] if r != "cortical_GM"]
    for sub, ses in core.scans("first"):
        for arm in CFG["primary_arms"]:
            _log(job_perturb(raw / "perturb_cortex", sub, ses, arm, ["cortical_GM"], w, extra, "cortical_GM", cache))
            _log(job_perturb(raw / "perturb_controls", sub, ses, arm, controls_regions, w, ivs, None, cache))
    for sub, ses in core.scans("repeat"):
        for arm in CFG["primary_arms"]:
            _log(job_perturb(raw / "perturb_repeat", sub, ses, arm, CFG["regions"], w, ivs, None, cache))
    for sub, _ses in core.scans("first"):
        _log(job_step3(raw / "step3", sub, CFG["regions"], w, cache))
    for sub, ses in core.scans("all"):
        for arm in CFG["primary_arms"]:
            names = [n for n in v1 + v2 if not (n.startswith("V4") and ses != "ses-01")]
            _log(job_variants(raw / "variants", sub, ses, arm, w, names, cache))
    _log(job_controls(raw / "controls", "controlsB", others, CFG["controls"]["replicates"], True,
                      limit=CFG["control_limit"]))
    for sub, ses in core.scans("all"):
        _log(job_erosion(raw / "erosion", sub, ses))


CAP_S = [float("inf")]


def _log(stem):
    if time.time() - T0 > CAP_S[0]:
        raise SystemExit(f"hard wall-time cap of {CAP_S[0]:.0f} s reached: stopping (no further jobs)")
    import shutil
    used = sum(f.stat().st_size for f in core.RAW_ROOT.rglob("*") if f.is_file()) / 2 ** 30
    if used > CFG["caps"]["raw_disk_gb"]:
        raise SystemExit(f"raw disk cap reached ({used:.2f} GB > {CFG['caps']['raw_disk_gb']} GB): stopping")
    if shutil.disk_usage(core.RAW_ROOT).free / 2 ** 30 < CFG["caps"]["min_free_disk_gb"]:
        raise SystemExit("free disk below the preregistered minimum: stopping")
    if stem:
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        print(f"[{time.time() - T0:7.0f} s] {stem.parent.name}/{stem.name}: {meta['wall_s']:.1f} s, "
              f"peak {meta['peak_mem_mb']:.0f} MB", flush=True)


def gate_ok(raw_root: Path) -> dict:
    gate = HERE / "gate" / "stage_A_gate.json"
    if not gate.is_file():
        raise SystemExit("Stage B blocked: gate/stage_A_gate.json missing (run the verifier on Stage A)")
    g = json.loads(gate.read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for p in sorted((raw_root / "A").rglob("*.json")):
        h.update(p.read_bytes())
    if g.get("stage_A_outputs_sha256") != h.hexdigest():
        raise SystemExit("Stage B blocked: Stage A outputs changed since the gate was written")
    if g.get("decision") != "CONTINUE":
        raise SystemExit(f"Stage B blocked by gate decision {g.get('decision')}: {g.get('reasons')}")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    root = HERE / ("raw_smoke" if a.smoke else "raw")
    core.RAW_ROOT = root
    if a.stage == "B" and not a.smoke:
        gate_ok(root)
    cap = CFG["caps"][f"stage_{a.stage}_wall_hours"] * 3600
    CAP_S[0] = cap
    (stage_A if a.stage == "A" else stage_B)(root / a.stage, a.smoke)
    print(f"stage {a.stage} {'smoke ' if a.smoke else ''}done in {time.time() - T0:.0f} s (cap {cap:.0f} s)")


if __name__ == "__main__":
    main()
