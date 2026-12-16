"""Core helpers for the staged CDMD voxel-level estimator audit (v2; successor of commit 6150cfd).

Read-only reuse of the original fitting path: scripts/fit_data.load_dwi_and_average (signal assembly),
madi.fitters.prepare_bayes_candidates (candidate set), analysis/cdmd_cohort common.Geom / prior_explainer.native_rows
(voxel mapping). The posterior arithmetic is the one of finegrid/fit_gm_cohort.py (quadrature prior, v_i 0.40-0.99,
no free water, Gaussian likelihood, fixed S0), evaluated in torch float64 for speed and also returning
geometry-level statistics (log p_g, mu_g = E[k | g, y]) for attribution. The 0.015 trust floor is never applied:
trust_floor_guard() makes any call to madi.fisher_crlb.fit_trust_floor_masks raise.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
for _p in (REPO, REPO / "scripts", REPO / "analysis/cdmd_cohort/scripts", REPO / "analysis/cdmd_cohort/pi_update"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import os
CONFIG_PATH = Path(os.environ.get("CDMD_AUDIT_CONFIG", STUDY / "config" / "audit_config.json"))
RAW_ROOT = STUDY / "raw"
CODE_FILES = ["src/core.py", "src/attribution.py", "src/variants.py", "src/controls.py", "run_stage.py"]
torch.set_num_threads(8)


# --------------------------------------------------------------------------- config and provenance

@lru_cache(maxsize=1)
def cfg() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=None)
def sha256_cached(path: str) -> str:
    return sha256(Path(path))


def code_sha256() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode())
        h.update((STUDY / rel).read_bytes())
    return h.hexdigest()


def provenance(inputs: dict[str, Path] | None = None) -> dict:
    c = cfg()
    return dict(config_sha256=sha256(CONFIG_PATH), code_sha256=code_sha256(),
                library_sha256=sha256_cached(str(REPO / c["library"])),
                inputs={k: sha256_cached(str(p)) for k, p in sorted((inputs or {}).items())})


def write_job(stem: Path, arrays: dict, meta: dict):
    """Write <stem>.npz then <stem>.json (the JSON is the completion marker)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    meta = dict(meta, npz_sha256=sha256(stem.with_suffix(".npz")))
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")


def job_done(stem: Path, prov: dict) -> bool:
    """True only if a finished output exists AND its provenance equals the current one; a stale output is an error."""
    js = stem.with_suffix(".json")
    if not js.is_file():
        return False
    meta = json.loads(js.read_text(encoding="utf-8"))
    for k in ("config_sha256", "code_sha256", "library_sha256", "inputs"):
        if meta.get("provenance", {}).get(k) != prov[k]:
            raise RuntimeError(f"{js}: existing output has different {k}; refusing to reuse it. "
                               "Move it aside (do not delete) and rerun.")
    if sha256(stem.with_suffix(".npz")) != meta["npz_sha256"]:
        raise RuntimeError(f"{stem}.npz does not match the hash recorded in its JSON")
    return True


# --------------------------------------------------------------------------- trust floor guard

class TrustFloorUsed(RuntimeError):
    pass


@contextlib.contextmanager
def trust_floor_guard():
    """Any call to the fit-time trust floor inside this block raises; yields a record for the job JSON."""
    import madi.fisher_crlb as FC
    orig = FC.fit_trust_floor_masks
    rec = {"guard_active": True, "calls": 0}

    def _blocked(*a, **k):
        rec["calls"] += 1
        raise TrustFloorUsed("the 0.015 trust floor must stay disabled in this audit")

    FC.fit_trust_floor_masks = _blocked
    try:
        yield rec
    finally:
        FC.fit_trust_floor_masks = orig


# --------------------------------------------------------------------------- scans, voxels

def scans(which: str) -> list[tuple[str, str]]:
    c = cfg()
    first = [(f"sub-{n:03d}", "ses-01") for n in range(1, c["first_visits"] + 1)]
    rep = [(f"sub-{n:03d}", "ses-02") for n in range(1, c["repeats"] + 1)]
    return {"first": first, "repeat": rep, "all": first + rep}[which]


def _radical_inverse_order(n: int) -> np.ndarray:
    r = np.zeros(n)
    for i in range(n):
        x, f, k = 0.0, 0.5, i
        while k:
            x += f * (k & 1)
            k >>= 1
            f *= 0.5
        r[i] = x
    return np.argsort(r, kind="stable")


def stratified_order(ras_idx: np.ndarray, shape, n_z: int = 4) -> np.ndarray:
    """Deterministic spatially stratified order (identical rule to v1, commit 6150cfd): 16 strata (x median,
    y median, 4 z-quantile slabs); radical-inverse order of RAS-flat-index rank within stratum; round-robin.
    Every prefix is a nested sample. Returns positions into ras_idx."""
    ras_idx = np.asarray(ras_idx, np.int64)
    x, y, z = np.unravel_index(ras_idx, shape)
    sx = (x >= np.median(x)).astype(int)
    sy = (y >= np.median(y)).astype(int)
    edges = np.quantile(z, np.linspace(0, 1, n_z + 1)[1:-1])
    sz = np.searchsorted(edges, z, side="right")
    stratum = (sx * 2 + sy) * n_z + sz
    queues = []
    for s in range(4 * n_z):
        pos = np.flatnonzero(stratum == s)
        pos = pos[np.argsort(ras_idx[pos], kind="stable")]
        queues.append(list(pos[_radical_inverse_order(len(pos))]))
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    order = np.asarray(out, np.int64)
    assert len(order) == len(ras_idx) and len(np.unique(order)) == len(order)
    return order


def stored_fit(sub: str, ses: str, arm: str) -> dict:
    with np.load(REPO / cfg()["stored_fits"] / f"{sub}_{ses}_{arm}.npz") as z:
        return {k: z[k] for k in z.files}


def stored_fit_path(sub, ses, arm) -> Path:
    return REPO / cfg()["stored_fits"] / f"{sub}_{ses}_{arm}.npz"


def canonical_shape(mask_path) -> tuple:
    import nibabel as nib
    return tuple(nib.as_closest_canonical(nib.load(str(mask_path))).shape[:3])


def select_voxels(sub, ses, regions, n_take):
    """(ras_idx, region code) for the given regions: the first n_take of the stratified order (None = all).
    The selection depends only on the scan (stored A1 fit voxel list), so it is identical across arms."""
    import common as C
    st = stored_fit(sub, ses, cfg()["primary_arms"][0])
    mask_path, _ = C.seg_files(sub, ses, "real")
    shape = canonical_shape(mask_path)
    ras, reg = [], []
    for r in regions:
        ri = cfg()["stored_region_index"][r]
        pos = np.flatnonzero(st["region"] == ri)
        order = stratified_order(st["ras_idx"][pos], shape)
        take = order if n_take is None else order[:n_take]
        ras.append(st["ras_idx"][pos[take]])
        reg.append(np.full(len(take), ri, np.int8))
    return np.concatenate(ras), np.concatenate(reg)


# --------------------------------------------------------------------------- data loading

def arm_files(sub, ses, arm, part="real"):
    import common as C
    pre = "part-real_" if part == "real" else ""
    d = C.PREP / sub / ses / "dwi" / "arms"
    return [(D, d / f"{sub}_{ses}_{pre}arm-{arm}_acq-delta{D}_dwi") for D in cfg()["arms"][arm]]


def load_scan_arm(sub, ses, arm, lib_b_values, part="real"):
    """S/S0 shell means in fit_data column order, for the REAL-part brain mask (also for magnitude, so voxel
    identity is shared). Returns measured, fit_triples, mask_idx, shape, mask_path, s0, inputs (for provenance)."""
    import common as C
    import fit_data as FD
    specs, inputs = [], {}
    for D, stem in arm_files(sub, ses, arm, part):
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
        inputs[f"{part}_{arm}_D{D}_nii"] = Path(f"{stem}.nii.gz")
        inputs[f"{part}_{arm}_D{D}_bval"] = Path(f"{stem}.bval")
    mask_path, seg_path = C.seg_files(sub, ses, "real")
    inputs["mask"], inputs["seg"] = mask_path, seg_path
    inputs[f"stored_{arm}"] = stored_fit_path(sub, ses, cfg()["primary_arms"][0])
    measured, fit_triples, _aff, mask_idx, shape, extras, _s = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None, return_raw=True)
    return dict(measured=np.asarray(measured, float), s0=np.asarray(extras["s0"], float),
                fit_triples=[tuple(map(float, t)) for t in fit_triples], mask_idx=mask_idx, shape=tuple(shape),
                mask_path=mask_path, inputs=inputs)


def rows_for(data, ras):
    import prior_explainer as PE
    rows = PE.native_rows(data["mask_path"], data["mask_idx"], data["shape"], ras)
    if (rows < 0).any():
        raise RuntimeError("selected voxel outside the fit mask")
    return rows


def prep_sidecar(sub, ses, Delta, part="real") -> dict:
    import common as C
    return json.loads(C.prep_file(sub, ses, part, Delta, "json").read_text(encoding="utf-8"))


def shell_counts(sub, ses, Delta, part="real") -> dict:
    d = prep_sidecar(sub, ses, Delta, part)
    return dict(n_b0=int(d["b0"]["n_volumes_averaged"]),
                shells={str(int(round(s["b_s_mm2"]))): int(s["n_directions_averaged"]) for s in d["shells_kept"]})


# --------------------------------------------------------------------------- library and candidates

@lru_cache(maxsize=2)
def library(path: str | None = None):
    from madi.library import load_library, load_library_meta
    p = str(REPO / (path or cfg()["library"]))
    return load_library(p), load_library_meta(p)


class Candidates:
    """Candidate set of one fit_triples key, reordered geometry-major (G geometries x 51 rates)."""

    def __init__(self, fit_triples, lib_path: str | None = None):
        from madi.fitters import prepare_bayes_candidates
        e = cfg()["estimator"]
        lib, meta = library(lib_path)
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=e["vi_min"], vi_max=e["vi_max"], rho_max=None,
            include_free_water=e["include_free_water"])
        L, k, r, V, q = (np.asarray(a, float) for a in (L, kios, rhos, Vs, q))
        _g, gix = np.unique(np.c_[r, V], axis=0, return_inverse=True)
        gix = gix.ravel()
        order = np.lexsort((k, gix))
        self.fit_triples = list(fit_triples)
        self.n = len(k)
        self.G = int(gix.max()) + 1
        if self.n % self.G:
            raise RuntimeError("candidates are not a full geometry x rate grid")
        self.nk = self.n // self.G
        self.L, self.k, self.rho, self.V, self.q = L[order], k[order], r[order], V[order], q[order]
        self.vi = self.rho * self.V * 1e-6
        self.kgrid = self.k.reshape(self.G, self.nk)
        gv = self.vi.reshape(self.G, self.nk)
        if np.ptp(gv, axis=1).max() > 1e-12:
            raise RuntimeError("v_i varies within a geometry")
        self.geom_vi = gv[:, 0]
        self.P = np.c_[self.k, self.rho, self.V, self.vi]
        self.t_L = torch.from_numpy(self.L)
        self.t_L2 = (self.t_L ** 2).sum(1)
        self.t_logq = torch.log(torch.from_numpy(self.q))
        self.t_P = torch.from_numpy(self.P)
        self.t_kgrid = torch.from_numpy(self.kgrid)


def expected_candidate_count(lib_path: str | None = None) -> int:
    """Entries with v_i in [vi_min, vi_max] and not free water: what a fit without any trust floor must use."""
    e = cfg()["estimator"]
    with np.load(REPO / (lib_path or cfg()["library"])) as z:
        ok = (z["vis"] >= e["vi_min"]) & (z["vis"] <= e["vi_max"]) & ~z["is_free_water"]
        return int(ok.sum())


# --------------------------------------------------------------------------- posterior

def gaussian_loglik(sigma):
    s2 = 2.0 * sigma ** 2

    def ll(x, cand, sl=None):
        sse = (x ** 2).sum(1)[:, None] + cand.t_L2[None, :] - 2 * x @ cand.t_L.T
        return -sse.clamp_min(0) / s2
    return ll


def fit(m: np.ndarray, cand: Candidates, loglik=None, geom=False, chunk: int = 512) -> dict:
    """Posterior means (k, rho, V, v_i) per row of m; with geom=True also log p_g (normalized) and mu_g."""
    loglik = loglik or gaussian_loglik(cfg()["estimator"]["sigma_m"])
    mt = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float64))
    means, logp, mu = [], [], []
    for s in range(0, len(m), chunk):
        x = mt[s:s + chunk]
        lw = cand.t_logq[None, :] + loglik(x, cand, slice(s, s + len(x)))
        lse = torch.logsumexp(lw, 1)
        w = torch.exp(lw - lse[:, None])
        means.append(w @ cand.t_P)
        if geom:
            lwg = lw.view(len(x), cand.G, cand.nk)
            lg = torch.logsumexp(lwg, 2)
            logp.append(lg - lse[:, None])
            mu.append((torch.exp(lwg - lg[:, :, None]) * cand.t_kgrid[None]).sum(2))
    out = {"means": torch.cat(means).numpy()}
    if geom:
        out["logp_g"], out["mu_g"] = torch.cat(logp).numpy(), torch.cat(mu).numpy()
    return out
