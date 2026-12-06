"""Shard schema (lead-owned). The runner writes, the merger enforces, Stage 2 reads.

Every shard is `<run_id>.npz` + `<run_id>.json`. The npz holds `meta_json` (0-d str) plus the arrays
below. `nb` = n_batches of the run (manifest). Shapes use units.N_PAIRS (8), units.N_B (32),
units.N_DIR_SET (64), units.N_SNAP (13).
"""
from __future__ import annotations

from . import units as U

SCHEMA_VERSION = 1

CELL_COUNTERS = (
    "proposals", "accepts_fast", "accepts_neighbor", "wall_rejects", "tunnel_blocks",
    "soma_to_process", "process_to_soma", "cell_violations", "outside_violations",
)
LATTICE_TALLIES = (
    "proposals", "cross_out_accepted", "cross_in_accepted", "double_cross_accepted",
    "attempt_out_rejected", "attempt_in_rejected", "double_cross_rejected",
    "steps_inside", "steps_outside", "n_start_inside",
)
N_TAU_BINS = int(U.T_MAX_MS) + 1   # 1-ms bins, last bin = never (tau = -1)


def _signal_block(suffix=""):
    s = suffix
    return {
        f"S_powder{s}": ("f8", ("nb", U.N_PAIRS, U.N_B)),
        f"S_dir_cos{s}": ("f4", ("nb", U.N_PAIRS, U.N_B, U.N_DIR_SET)),
        f"S_dir_sin{s}": ("f4", ("nb", U.N_PAIRS, U.N_B, U.N_DIR_SET)),
        f"M2{s}": ("f8", ("nb", U.N_PAIRS, 3, 3)),
        f"soma_occ{s}": ("i8", ("nb", U.N_SNAP + 1)),
        f"counters{s}": ("i8", ("nb", len(CELL_COUNTERS))),
    }


COMMON = {
    "batch_seed": ("i8", ("nb",)),
    "n_walkers": ("i8", ("nb",)),
}

SCHEMA = {
    "voxel": {**COMMON, **_signal_block()},
    "convergence": {**COMMON, **_signal_block()},
    "preflight": {**COMMON, **_signal_block()},
    "locality_pair": {
        **COMMON, **_signal_block("_A"), **_signal_block("_B"),
        "enc_count": ("i8", ("nb", U.N_PAIRS)),          # walkers with 0 <= tau_step*ts <= delta+Delta
        "diverged": ("i8", ("nb", U.N_PAIRS)),           # walkers whose dM_A != dM_B (bitwise)
        "identity_violations": ("i8", ("nb",)),          # diverged at any time but tau == -1 (must be 0)
        "dS_powder": ("f8", ("nb", U.N_PAIRS, U.N_B)),   # mean over walkers of sinc_A - sinc_B
        "absdS_powder": ("f8", ("nb", U.N_PAIRS, U.N_B)),
        "dS_dir_cos": ("f4", ("nb", U.N_PAIRS, U.N_B, U.N_DIR_SET)),
        "dS_dir_sin": ("f4", ("nb", U.N_PAIRS, U.N_B, U.N_DIR_SET)),
        "absdS_dir": ("f4", ("nb", U.N_PAIRS, U.N_B, U.N_DIR_SET)),  # mean |e^{i phi_A} - e^{i phi_B}|
        "tau_hist": ("i8", ("nb", N_TAU_BINS)),
    },
    "lattice": {
        **COMMON, **_signal_block(),
        "lattice_tallies": ("i8", ("nb", len(LATTICE_TALLIES))),
        "first_exit_hist": ("i8", ("nb", N_TAU_BINS)),   # walkers starting inside, first exit in 1-ms bin
        "S_powder_in0": ("f8", ("nb", U.N_PAIRS, U.N_B)),   # sub-ensemble starting inside (sum / n_in0)
        "S_powder_out0": ("f8", ("nb", U.N_PAIRS, U.N_B)),  # sub-ensemble starting outside
    },
}

# Integer invariants the merger enforces (array name -> required value for every element).
ZERO_INVARIANTS = {
    "voxel": [("counters", "cell_violations"), ("counters", "outside_violations")],
    "convergence": [("counters", "cell_violations"), ("counters", "outside_violations")],
    "preflight": [("counters", "cell_violations"), ("counters", "outside_violations")],
    "locality_pair": [("counters_A", "cell_violations"), ("counters_A", "outside_violations"),
                      ("counters_B", "cell_violations"), ("counters_B", "outside_violations"),
                      ("identity_violations", None)],
    "lattice": [],
}


# ---- physical bookkeeping shared by simulate (writer) and merge (checker); pure python (lead, audit m2) ----
_MASK63 = (1 << 63) - 1
_MASK64 = (1 << 64) - 1


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def batch_seed(run_seed: int, batch: int) -> int:
    """Recorded identifier of a batch's random streams (unique across runs with distinct run seeds)."""
    return _splitmix(_splitmix(int(run_seed)) ^ (int(batch) + 1)) & _MASK63


def expected_walkers(walkers_per_batch: int, scale: float) -> int:
    return max(64, int(round(int(walkers_per_batch) * float(scale))))


def n_steps(ts_us: float) -> int:
    return int(round(U.T_MAX_MS / (float(ts_us) * 1e-3)))

