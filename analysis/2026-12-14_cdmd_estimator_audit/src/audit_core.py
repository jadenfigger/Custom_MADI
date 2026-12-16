"""Shared, read-only helpers for the CDMD voxel-level estimator audit (RDR §4.1 steps 1-4).

Reuses the original fitting path by import (scripts/fit_data.py loader, madi.fitters.prepare_bayes_candidates,
analysis/cdmd_cohort common.Geom and prior_explainer.native_rows). Nothing here writes outside the study folder.
The posterior is the one of analysis/cdmd_cohort/finegrid/fit_gm_cohort.py: quadrature prior, v_i 0.40-0.99,
no free water, Gaussian likelihood, fixed S0, sigma_m from the frozen config (0.010934), no trust floor.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
for p in (REPO, REPO / "scripts", REPO / "analysis/cdmd_cohort/scripts", REPO / "analysis/cdmd_cohort/pi_update"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CONFIG_PATH = STUDY / "config" / "audit_config.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- voxel selection

def _radical_inverse_order(n: int) -> np.ndarray:
    """Order 0..n-1 by base-2 radical inverse of the rank, so every prefix is spread evenly along the list."""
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
    """Deterministic, spatially stratified ordering of a region's voxels (no RNG).

    Strata: left/right (x median) x posterior/anterior (y median) x n_z z-quantile slabs = 4*n_z strata.
    Within a stratum, voxels are sorted by RAS flat index and visited in radical-inverse order; strata are
    interleaved round-robin. Any prefix of the returned order is therefore a nested, spatially spread sample:
    the first 256 entries are the pilot sample and longer prefixes contain it.
    Returns positions into ras_idx.
    """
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


# --------------------------------------------------------------------------- data loading

def arm_specs(sub: str, ses: str, arm: str, deltas: list[int]):
    import common as C
    import fit_data as FD
    d = C.PREP / sub / ses / "dwi" / "arms"
    specs, bvals = [], []
    for D in deltas:
        stem = d / f"{sub}_{ses}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
        bvals.append(Path(f"{stem}.bval"))
    return specs, bvals


def shell_inventory(bval_paths, deltas, lib_b_values) -> list[dict]:
    """Per input: b=0 count, kept shells with volume counts, dropped volumes (same matcher as fit_data)."""
    import fit_data as FD
    inv = []
    for D, p in zip(deltas, bval_paths):
        _raw, b0_idx, shells, n_dropped = FD.parse_bvals(str(p), lib_b_values)
        inv.append(dict(Delta=int(D), bval_file=p.name, n_b0=int(len(b0_idx)),
                        shells=[[float(b), int(len(ix))] for b, ix in shells], n_dropped=int(n_dropped)))
    return inv


def load_scan_arm(sub: str, ses: str, arm: str, deltas: list[int], lib_b_values):
    """Normalized shell means S/S0 (fit_data order), raw shell means, per-voxel S0, fit_triples, mask geometry."""
    import common as C
    import fit_data as FD
    specs, bvals = arm_specs(sub, ses, arm, deltas)
    mask_path, _ = C.seg_files(sub, ses, "real")
    measured, fit_triples, _aff, mask_idx, shape, extras, _sig = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None, return_raw=True)
    return dict(measured=np.asarray(measured, float), raw=np.asarray(extras["raw"], float),
                s0=np.asarray(extras["s0"], float), fit_triples=[tuple(map(float, t)) for t in fit_triples],
                mask_idx=mask_idx, shape=tuple(shape), mask_path=mask_path,
                inventory=shell_inventory(bvals, sorted(deltas), lib_b_values),
                prep_counts={int(D): prep_counts(sub, ses, D) for D in deltas},
                input_sha256={p.name: sha256(p) for p in bvals})


def prep_counts(sub: str, ses: str, Delta: int) -> dict:
    """Volumes averaged per shell before arm assembly, from the madi-prep sidecar (b=0 and every shell)."""
    import common as C
    with open(C.prep_file(sub, ses, "real", Delta, "json"), encoding="utf-8") as f:
        d = json.load(f)
    return dict(n_b0=int(d["b0"]["n_volumes_averaged"]),
                shells={str(int(round(s["b_s_mm2"]))): int(s["n_directions_averaged"]) for s in d["shells_kept"]})


def native_rows(mask_path, mask_idx, shape, ras):
    import prior_explainer as PE
    rows = PE.native_rows(mask_path, mask_idx, shape, ras)
    assert (rows >= 0).all(), "voxel outside fit mask"
    return rows


# --------------------------------------------------------------------------- posterior

class Candidates:
    """prepare_bayes_candidates output for one fit_triples key, with the frozen v_i/free-water settings."""

    def __init__(self, lib, meta, fit_triples, vi_min, vi_max, include_free_water=False):
        from madi.fitters import prepare_bayes_candidates
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=vi_min, vi_max=vi_max, rho_max=None,
            include_free_water=include_free_water)
        self.L = np.asarray(L, float)
        self.q = np.asarray(q, float)
        self.kio = np.asarray(kios, float)
        self.rho = np.asarray(rhos, float)
        self.V = np.asarray(Vs, float)
        self.vi = self.rho * self.V * 1e-6
        self.P = np.c_[self.kio, self.rho, self.V, self.vi]


def posterior_weights(m: np.ndarray, L: np.ndarray, q: np.ndarray, sigma: float) -> np.ndarray:
    """Same arithmetic as prior_explainer.posterior, with sigma passed explicitly."""
    sse = (m ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None, :] - 2 * m @ L.T
    lw = np.log(q)[None, :] - np.clip(sse, 0, None) / (2 * sigma ** 2)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(1, keepdims=True)


def posterior_means(m: np.ndarray, cand: Candidates, sigma: float, chunk: int = 400) -> np.ndarray:
    """Posterior means of (k_io, rho, V, v_i) per row of m, chunked as in fit_gm_cohort.py."""
    out = np.empty((len(m), 4))
    for s in range(0, len(m), chunk):
        out[s:s + chunk] = posterior_weights(m[s:s + chunk], cand.L, cand.q, sigma) @ cand.P
    return out


# --------------------------------------------------------------------------- stored fits and pair statistics

def stored_fit(fits_dir: Path, sub: str, ses: str, arm: str) -> dict:
    with np.load(fits_dir / f"{sub}_{ses}_{arm}.npz") as z:
        return {k: z[k] for k in z.files}


def pair_differences(x: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(len(x), 1)
    return x[i] - x[j]


def opposite_pairs(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int]:
    dx, dy = pair_differences(np.asarray(x, float)), pair_differences(np.asarray(y, float))
    return int((dx * dy < 0).sum()), int(len(dx)), int((dx * dy == 0).sum())


def repeat_scale(first: np.ndarray, repeat: np.ndarray) -> dict:
    """RDR §1 conventions: s_w = sqrt(sum d^2 / 2n), mean shift, margin m = 1.96 sqrt(2) s_w."""
    d = np.asarray(repeat, float) - np.asarray(first, float)
    sw = float(np.sqrt((d ** 2).sum() / (2 * len(d))))
    return dict(n=int(len(d)), mean_shift=float(d.mean()), s_w=sw, margin=float(1.96 * np.sqrt(2) * sw))
