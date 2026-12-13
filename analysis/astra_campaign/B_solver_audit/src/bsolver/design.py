"""Experimental design: acquisition grids, Sobol truths, fixtures, paired noise, shared multistarts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import qmc

from .frozen_truths import FROZEN_TRUTHS_HEX
from .util import rng_from_key, sha256_bytes


@dataclass(frozen=True)
class AcquisitionGrid:
    name: str
    Delta_ms: np.ndarray  # shape (M,)
    delta_ms: np.ndarray  # shape (M,)
    b_ms_um2: np.ndarray  # shape (M,)

    @property
    def size(self) -> int:
        return int(self.b_ms_um2.shape[0])


def build_grid_from_pairs(name: str, pairs: list[list[float]], b_shells: list[float]) -> AcquisitionGrid:
    deltas_big: list[float] = []
    deltas_small: list[float] = []
    bs: list[float] = []
    for big_d, small_d in pairs:
        for b in b_shells:
            deltas_big.append(float(big_d))
            deltas_small.append(float(small_d))
            bs.append(float(b))
    return AcquisitionGrid(
        name=name,
        Delta_ms=np.asarray(deltas_big, dtype=np.float64),
        delta_ms=np.asarray(deltas_small, dtype=np.float64),
        b_ms_um2=np.asarray(bs, dtype=np.float64),
    )


def get_train_grid(cfg: dict[str, Any]) -> AcquisitionGrid:
    g = cfg["grids"]["train"]
    return build_grid_from_pairs("train", g["pairs_Delta_delta_ms"], g["b_shells_ms_per_um2"])


def get_holdout_grid(cfg: dict[str, Any]) -> AcquisitionGrid:
    g = cfg["grids"]["holdout"]
    return build_grid_from_pairs("holdout", g["pairs_Delta_delta_ms"], g["b_shells_ms_per_um2"])


def get_rich_verification_grid(cfg: dict[str, Any]) -> AcquisitionGrid:
    g = cfg["grids"]["verification_rich"]
    pairs = [[float(D), float(d)] for D in g["Deltas_ms"] for d in g["deltas_ms"]]
    return build_grid_from_pairs("verification_rich", pairs, g["b_shells_ms_per_um2"])


def generate_frozen_sobol_truths(cfg: dict[str, Any]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return (truth_params [128,4] as [f, Dn, De, tau_ms], truth_ids, quartile_labels [0..3])."""
    td = cfg["truth_design"]
    n_truths = int(td["n_truths"])
    if n_truths != 128:
        raise ValueError(f"Expected 128 Sobol truths, got {n_truths}")

    parts = td["seed_key"].split("|")
    rng = rng_from_key(*parts)
    eng = qmc.Sobol(d=4, scramble=True, seed=rng)
    u = eng.random_base2(m=7)

    ranges = td["ranges"]
    f_lo, f_hi = ranges["f"]
    dn_lo, dn_hi = ranges["Dn_um2_per_ms"]
    de_lo, de_hi = ranges["De_um2_per_ms"]
    tau_lo, tau_hi = ranges["tau_ms_log_uniform"]

    arr = np.empty((128, 4), dtype=np.float64)
    arr[:, 0] = f_lo + u[:, 0] * (f_hi - f_lo)
    arr[:, 1] = dn_lo + u[:, 1] * (dn_hi - dn_lo)
    arr[:, 2] = de_lo + u[:, 2] * (de_hi - de_lo)
    arr[:, 3] = np.exp(np.log(tau_lo) + u[:, 3] * (np.log(tau_hi) - np.log(tau_lo)))
    regenerated = np.ascontiguousarray(arr, dtype="<f8")

    # r02 amendment: the frozen array is loaded from exact hex literals. Regenerating it on Linux differs by 1 ULP
    # in one tau value (libm exp/log rounding), which broke the bitwise hash on Sol. The frozen bytes must still
    # match the preregistered hash, and the regenerated design must agree with them within 1e-12 relative.
    arr = np.ascontiguousarray(
        np.array([[float.fromhex(x) for x in row] for row in FROZEN_TRUTHS_HEX], dtype=np.float64), dtype="<f8"
    )
    if arr.shape != (128, 4):
        raise RuntimeError(f"Frozen truth table has shape {arr.shape}, expected (128, 4)")
    observed_hash = sha256_bytes(arr.tobytes())
    expected_hash = td["frozen_array_sha256"]
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Frozen Sobol truth table hash mismatch: observed={observed_hash} != expected={expected_hash}"
        )
    max_rel = float(np.max(np.abs(regenerated - arr) / np.abs(arr)))
    if not max_rel <= 1e-12:
        raise RuntimeError(f"Regenerated Sobol design disagrees with frozen truths: max relative diff {max_rel:.3e}")

    truth_ids = [f"T{i:03d}" for i in range(n_truths)]
    # Equal-sized tau quartiles Q1..Q4 (0..3) by rank of tau
    ranks = np.argsort(np.argsort(arr[:, 3]))
    quartiles = (ranks // 32).astype(np.int64)
    return arr, truth_ids, quartiles


def get_verification_fixtures() -> dict[str, list[dict[str, Any]]]:
    """Separate hand-set interior points (16) + 8 parameter-box edge fixtures + 2 rich-grid recovery fixtures."""
    interior: list[dict[str, Any]] = []
    idx = 0
    for f in (0.30, 0.65):
        for dn in (1.7, 2.6):
            for de in (0.7, 1.3):
                for tau in (8.0, 75.0):
                    interior.append(
                        {
                            "id": f"INT_{idx:02d}",
                            "kind": "interior",
                            "params": np.array([f, dn, de, tau], dtype=np.float64),
                        }
                    )
                    idx += 1

    # 8 parameter-box edge fixtures touching primary bounds f=[0.05,0.95], Dn=[0.5,3.5], De=[0.2,2.5], tau=[1,150]
    edge_specs = [
        ("EDGE_00_all_low", [0.05, 0.5, 0.2, 1.0]),
        ("EDGE_01_all_high", [0.95, 3.5, 2.5, 150.0]),
        ("EDGE_02_low_f_high_Dn_fast_tau", [0.05, 3.5, 0.2, 1.0]),
        ("EDGE_03_high_f_low_Dn_slow_tau", [0.95, 0.5, 2.5, 150.0]),
        ("EDGE_04_mid_f_max_diff_fast_tau", [0.50, 3.5, 2.5, 1.0]),
        ("EDGE_05_mid_f_min_diff_slow_tau", [0.50, 0.5, 0.2, 150.0]),
        ("EDGE_06_low_f_equal_diff", [0.05, 2.0, 2.0, 12.0]),
        ("EDGE_07_high_f_max_contrast_slow", [0.95, 3.5, 0.2, 150.0]),
    ]
    edges = [
        {"id": eid, "kind": "edge", "params": np.array(vals, dtype=np.float64)}
        for eid, vals in edge_specs
    ]

    # Two distinct well-conditioned interior fixtures for richer-grid optimizer recovery tests (Line 54)
    recovery = [
        {
            "id": "REC_00_fast_high_contrast",
            "kind": "recovery",
            "params": np.array([0.38, 2.45, 0.80, 14.0], dtype=np.float64),
        },
        {
            "id": "REC_01_moderate_slow",
            "kind": "recovery",
            "params": np.array([0.62, 2.15, 0.95, 42.0], dtype=np.float64),
        },
    ]

    return {"interior": interior, "edge": edges, "all_24": interior + edges, "recovery": recovery}


def generate_paired_observations_for_truth(
    root_seed: int,
    truth_id: str,
    noiseless_train: np.ndarray,
    snr_levels: Sequence[float] = (50.0, 100.0),
    n_draws: int = 16,
    stage: str = "prod_obs",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate unconcealed real observations [1 + len(snr_levels)*n_draws, M_train] paired across arms."""
    m = noiseless_train.shape[0]
    rows: list[np.ndarray] = [noiseless_train.copy()]
    meta: list[dict[str, Any]] = [
        {"vec_idx": 0, "truth_id": truth_id, "snr": 0.0, "sigma": 0.0, "draw_id": -1, "tag": "noiseless"}
    ]
    vec_idx = 1
    for snr in snr_levels:
        sigma = 1.0 / float(snr)
        snr_tag = f"snr{int(round(snr))}"
        for draw_id in range(n_draws):
            rng = rng_from_key(root_seed, stage, truth_id, snr_tag, draw_id, "gaussian_noise")
            noise = rng.normal(loc=0.0, scale=sigma, size=m)
            rows.append(noiseless_train + noise)
            meta.append(
                {
                    "vec_idx": vec_idx,
                    "truth_id": truth_id,
                    "snr": float(snr),
                    "sigma": sigma,
                    "draw_id": int(draw_id),
                    "tag": f"{snr_tag}_d{draw_id:02d}",
                }
            )
            vec_idx += 1
    return np.vstack(rows).astype(np.float64), meta


def generate_shared_multistarts(
    root_seed: int,
    case_id: str,
    vec_tag: str,
    n_starts: int,
    stage: str = "multistart",
    margin: float = 0.02,
) -> np.ndarray:
    """Shared low-discrepancy starting points in unit-scaled coordinates z in [margin, 1-margin]^4.

    Never uses truth initialization; shared identically across N, F2, F8, Fstar for a given observation vector.
    """
    rng = rng_from_key(root_seed, stage, case_id, vec_tag, f"starts_{n_starts}")
    # Next power of 2 >= n_starts for balanced Sobol scrambling, then take first n_starts points
    m_pow = int(np.ceil(np.log2(max(n_starts, 2))))
    eng = qmc.Sobol(d=4, scramble=True, seed=rng)
    u = eng.random_base2(m=m_pow)[:n_starts]
    return np.ascontiguousarray(margin + u * (1.0 - 2.0 * margin), dtype=np.float64)
