#!/usr/bin/env python3
"""Extract a protocol-specific sub-library from a MADI universal library.

The universal library stores S/S0 on a (delta, Delta) x b grid
(``col = pair_idx * n_b + b_idx``).  This tool keeps only the requested
(delta, Delta) pairs and a requested set of b-values, so that fits against a
fixed acquisition protocol do not have to hold the whole 15 GB library in RAM.
Every library entry (kio, rho, V, weights, ...) is preserved, so candidate
sets and Bayes priors are identical to the parent library.

* Only the needed ``vectors`` columns are read, through a memory map of the
  uncompressed ZIP member.  ``entry_metadata_json`` and the v5 Monte-Carlo
  diagnostic arrays are never loaded (``signal_variance`` is read only for the
  handful of validation columns).
* A target b that lies on the library grid is copied exactly.  A target b that
  is *not* on the grid is interpolated per entry and per pair along b from that
  pair's grid columns.  The default method is chosen by leave-one-out
  validation on the grid: PCHIP on log(S) versus PCHIP on S.  The log method
  falls back to the linear-S method for any (entry, pair) whose signal is
  <= ``LOG_FLOOR`` (free water at high b).
* The fitter performs no b interpolation (it snaps data b to a library b within
  30 s/mm^2), so extracting here is the only place interpolation happens, and
  it is recorded in the JSON sidecar.

Output: a v5-compatible ``.npz`` (without the diagnostic arrays, which
``load_library`` tolerates) plus ``<output>.json`` with provenance.

Example
-------
    python scripts/prepare_protocol_library.py \\
        --output data/libraries/madi_cdmd_d8_D19-49.npz \\
        --pairs 8,19 8,49 \\
        --b-values 0 1500 2300 2400 3450 4250 4750 6000 6750 9850
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import struct
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

DEFAULT_INPUT = "data/libraries/madi_dense_universal_remediated.npz"

# Signal at or below this (S/S0) is not safe to take a logarithm of.
LOG_FLOOR = 1e-6
# A target b within this of a grid b is treated as that grid column.
GRID_MATCH_TOL = 1e-6
# Leave-one-out validation window and acceptance criterion.
LOO_B_MIN = 1000.0
LOO_B_MAX = 11500.0
ACCEPT_B_MIN = 1000.0
ACCEPT_B_MAX = 10000.0
ACCEPT_P99_ABS_ERROR = 1e-3
METHODS = ("log", "linear")
ROW_CHUNK = 2048

# Per-entry arrays copied unchanged (all small, 1-D over entries).
PER_ENTRY_ARRAYS = (
    "kios", "rhos", "Vs", "vis", "nominal_kios", "nominal_rhos", "nominal_Vs",
    "weights", "pps", "kio_analytic_eq5", "is_free_water",
)
SCALAR_ARRAYS = ("library_schema", "has_weights", "h_ms")


# ---------------------------------------------------------------------------
# NPZ access
# ---------------------------------------------------------------------------

def npy_member_layout(path: Path, array_name: str):
    """Return (dtype, shape, fortran_order, data_offset) of an uncompressed NPZ member."""
    member = f"{array_name}.npy"
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError(f"{path}:{member} is compressed; cannot memory-map it.")
        with Path(path).open("rb") as fh:
            fh.seek(info.header_offset)
            local = fh.read(30)
            if len(local) != 30 or local[:4] != b"PK\x03\x04":
                raise RuntimeError(f"invalid local ZIP header for {member}")
            name_len, extra_len = struct.unpack("<HH", local[26:30])
            fh.seek(info.header_offset + 30 + name_len + extra_len)
            if fh.read(6) != b"\x93NUMPY":
                raise RuntimeError(f"{member} does not contain an NPY payload")
            major, minor = struct.unpack("BB", fh.read(2))
            if (major, minor) == (1, 0):
                header_len = struct.unpack("<H", fh.read(2))[0]
            elif major in (2, 3):
                header_len = struct.unpack("<I", fh.read(4))[0]
            else:
                raise RuntimeError(f"unsupported NPY version {(major, minor)}")
            header = ast.literal_eval(fh.read(header_len).decode("latin1"))
            offset = fh.tell()
    return (np.dtype(header["descr"]), tuple(int(x) for x in header["shape"]),
            bool(header["fortran_order"]), offset)


def member_memmap(path: Path, array_name: str) -> np.memmap:
    dtype, shape, fortran, offset = npy_member_layout(path, array_name)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape,
                     order="F" if fortran else "C")


# ---------------------------------------------------------------------------
# Interpolation along b
# ---------------------------------------------------------------------------

def interpolate_along_b(grid_b, grid_s, target_b, method: str):
    """Interpolate ``grid_s`` (n, n_grid) to ``target_b`` along axis 1.

    Returns ``(values (n, n_target), n_fallback_rows)`` where the second item
    counts rows that used the linear-S PCHIP fallback inside the log method.
    """
    grid_b = np.asarray(grid_b, dtype=float)
    target_b = np.asarray(target_b, dtype=float)
    grid_s = np.asarray(grid_s, dtype=float)
    if method == "linear":
        return PchipInterpolator(grid_b, grid_s, axis=1, extrapolate=False)(target_b), 0
    if method != "log":
        raise ValueError(f"unknown interpolation method {method!r}")
    safe = np.all(grid_s > LOG_FLOOR, axis=1)
    out = np.empty((grid_s.shape[0], target_b.size), dtype=float)
    if safe.any():
        logs = np.log(grid_s[safe])
        out[safe] = np.exp(PchipInterpolator(grid_b, logs, axis=1, extrapolate=False)(target_b))
    if (~safe).any():
        out[~safe] = PchipInterpolator(grid_b, grid_s[~safe], axis=1,
                                       extrapolate=False)(target_b)
    return out, int((~safe).sum())


# ---------------------------------------------------------------------------
# Leave-one-out validation
# ---------------------------------------------------------------------------

def _abs_stats(err):
    err = np.abs(err)
    return {"median": float(np.median(err)), "p99": float(np.percentile(err, 99)),
            "max": float(err.max())}


def leave_one_out(path: Path, pair_indices, n_b: int, grid_b, *, with_noise: bool = True):
    """Leave-one-out interpolation error for interior grid b at the given pairs.

    Returns a list of rows, one per (pair, b, method).
    """
    grid_b = np.asarray(grid_b, dtype=float)
    vectors = member_memmap(path, "vectors")
    variance = None
    if with_noise:
        try:
            variance = member_memmap(path, "signal_variance")
        except (KeyError, RuntimeError):
            variance = None
    rows = []
    for pair in pair_indices:
        block = np.asarray(vectors[:, pair * n_b:(pair + 1) * n_b], dtype=float)
        for j, b in enumerate(grid_b):
            if not (LOO_B_MIN <= b <= LOO_B_MAX) or j == 0 or j == len(grid_b) - 1:
                continue
            keep = np.arange(len(grid_b)) != j
            truth = block[:, j]
            sd = None
            if variance is not None:
                sd = np.sqrt(np.maximum(np.asarray(variance[:, pair * n_b + j], dtype=float), 0.0))
            for method in METHODS:
                pred, n_fallback = interpolate_along_b(grid_b[keep], block[:, keep], [b], method)
                err = pred[:, 0] - truth
                row = {"pair_index": int(pair), "b": float(b), "method": method,
                       "n_entries": int(truth.size), "n_log_fallback": n_fallback,
                       "abs_error": _abs_stats(err)}
                if sd is not None:
                    ok = sd > 0
                    ratio = np.abs(err[ok]) / sd[ok]
                    row["error_over_mc_sd"] = {
                        "n_entries": int(ok.sum()),
                        "median": float(np.median(ratio)),
                        "p99": float(np.percentile(ratio, 99)),
                        "max": float(ratio.max()),
                    }
                rows.append(row)
    return rows


def summarise_loo(rows, b_min=ACCEPT_B_MIN, b_max=ACCEPT_B_MAX,
                  max_p99=ACCEPT_P99_ABS_ERROR):
    """Worst-case p99 |error| per method over the acceptance window."""
    summary = {}
    for method in METHODS:
        sel = [r for r in rows if r["method"] == method and b_min <= r["b"] <= b_max]
        worst = max((r["abs_error"]["p99"] for r in sel), default=float("nan"))
        summary[method] = {
            "worst_p99_abs_error": worst,
            "window_b": [float(b_min), float(b_max)],
            "passes": bool(np.isfinite(worst) and worst < max_p99),
        }
    return summary


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def parse_pairs(tokens):
    pairs = []
    for token in tokens:
        parts = token.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"--pairs entries must be 'delta,Delta' in ms, got {token!r}")
        pairs.append((float(parts[0]), float(parts[1])))
    return pairs


def locate_pairs(pairs, lib_deltas, lib_Deltas):
    indices = []
    for delta, Delta in pairs:
        hit = np.where((np.abs(lib_deltas - delta) < 1e-9) & (np.abs(lib_Deltas - Delta) < 1e-9))[0]
        if hit.size != 1:
            raise ValueError(f"(delta={delta:g}, Delta={Delta:g}) ms is not a unique stored pair.")
        indices.append(int(hit[0]))
    return sorted(set(indices))


def build_sublibrary(source: Path, pairs, target_b=None, method: str = "auto",
                     validate: bool = True, accept_b_min: float = ACCEPT_B_MIN,
                     accept_b_max: float = ACCEPT_B_MAX,
                     max_p99: float = ACCEPT_P99_ABS_ERROR, note: str | None = None):
    """Compute the sub-library arrays and provenance (no files written).

    Returns ``(payload, sidecar)``.
    """
    source = Path(source)
    with np.load(source, allow_pickle=False) as data:
        lib_deltas = np.asarray(data["pair_deltas"], dtype=float)
        lib_Deltas = np.asarray(data["pair_Deltas"], dtype=float)
        grid_b = np.asarray(data["b_values"], dtype=float)
        n_b = int(data["n_b"])
        small = {name: np.asarray(data[name]) for name in PER_ENTRY_ARRAYS + SCALAR_ARRAYS
                 if name in data.files}
        build_meta = json.loads(str(data["build_metadata_json"])) \
            if "build_metadata_json" in data.files else {}
    if grid_b.size != n_b:
        raise ValueError(f"n_b={n_b} but b_values has {grid_b.size} entries")
    pair_indices = locate_pairs(pairs, lib_deltas, lib_Deltas)

    target = grid_b.copy() if target_b is None else np.unique(np.asarray(target_b, dtype=float))
    if target.min() < grid_b.min() - GRID_MATCH_TOL or target.max() > grid_b.max() + GRID_MATCH_TOL:
        raise ValueError(f"target b-values {target.tolist()} outside library range "
                         f"[{grid_b.min():g}, {grid_b.max():g}] (no extrapolation).")
    nearest = np.argmin(np.abs(target[:, None] - grid_b[None, :]), axis=1)
    on_grid = np.abs(grid_b[nearest] - target) < GRID_MATCH_TOL
    interpolated = target[~on_grid]

    vectors = member_memmap(source, "vectors")
    n_entries = vectors.shape[0]
    if vectors.shape[1] != lib_deltas.size * n_b:
        raise ValueError("vectors width != n_pairs * n_b")

    validation = None
    chosen = method
    if interpolated.size:
        if validate:
            rows = leave_one_out(source, pair_indices, n_b, grid_b)
            summary = summarise_loo(rows, accept_b_min, accept_b_max, max_p99)
            validation = {"leave_one_out": rows, "summary": summary,
                          "acceptance": {"b_range": [float(accept_b_min), float(accept_b_max)],
                                         "p99_abs_error_below": float(max_p99)}}
            if method == "auto":
                passing = [m for m in METHODS if summary[m]["passes"]]
                if not passing:
                    raise RuntimeError(
                        "no interpolation method meets the acceptance criterion "
                        f"(p99 |error| < {max_p99:g} for {accept_b_min:g} <= b <= "
                        f"{accept_b_max:g}): {json.dumps(summary)}")
                chosen = min(passing, key=lambda m: summary[m]["worst_p99_abs_error"])
            elif not summary[method]["passes"]:
                raise RuntimeError(f"method {method!r} fails validation: {json.dumps(summary[method])}")
        elif method == "auto":
            chosen = "log"
    else:
        chosen = None

    n_out_b = target.size
    out = np.empty((n_entries, len(pair_indices) * n_out_b), dtype=vectors.dtype)
    n_fallback = 0
    for p, pair in enumerate(pair_indices):
        base = pair * n_b
        for start in range(0, n_entries, ROW_CHUNK):
            rows = slice(start, min(start + ROW_CHUNK, n_entries))
            dest = out[rows, p * n_out_b:(p + 1) * n_out_b]
            block = np.asarray(vectors[rows, base:base + n_b], dtype=float)
            if on_grid.any():
                dest[:, on_grid] = block[:, nearest[on_grid]]
            if interpolated.size:
                values, fb = interpolate_along_b(grid_b, block, interpolated, chosen)
                dest[:, ~on_grid] = values
                n_fallback += fb
    if not np.all(np.isfinite(out)):
        raise RuntimeError("non-finite values in the extracted sub-library")

    columns = []
    for pair in pair_indices:
        per_b = []
        for k, b in enumerate(target):
            if on_grid[k]:
                per_b.append({"b": float(b), "interpolated": False,
                              "source_columns": [int(pair * n_b + nearest[k])]})
            else:
                per_b.append({"b": float(b), "interpolated": True,
                              "source_columns": list(range(int(pair * n_b), int(pair * n_b + n_b)))})
        columns.append({"pair_index": int(pair), "delta_ms": float(lib_deltas[pair]),
                        "Delta_ms": float(lib_Deltas[pair]), "columns": per_b})

    stat = source.stat()
    sidecar = {
        "source": {"path": str(source), "size_bytes": int(stat.st_size),
                   "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": [{"delta_ms": float(lib_deltas[i]), "Delta_ms": float(lib_Deltas[i]),
                   "source_pair_index": int(i)} for i in pair_indices],
        "target_b_values": target.tolist(),
        "source_grid_b_values": grid_b.tolist(),
        "interpolated_b_values": interpolated.tolist(),
        "exact_grid_b_values": target[on_grid].tolist(),
        "interpolation": None if not interpolated.size else {
            "method": ("pchip_log_signal" if chosen == "log" else "pchip_signal"),
            "log_floor": LOG_FLOOR if chosen == "log" else None,
            "n_entry_pair_log_fallbacks_to_linear": n_fallback,
            "axis": "b, per entry and per pair, from that pair's grid columns",
            "extrapolation": False,
        },
        "source_columns": columns,
        "n_entries": int(n_entries),
        "n_columns": int(out.shape[1]),
        "validation": validation,
        "note": note,
    }

    pair_idx_arr = np.asarray(pair_indices)
    payload = dict(small)
    payload["vectors"] = out
    payload["pair_deltas"] = lib_deltas[pair_idx_arr]
    payload["pair_Deltas"] = lib_Deltas[pair_idx_arr]
    payload["b_values"] = target
    payload["n_b"] = np.array(n_out_b)
    build_meta["protocol_subset"] = {
        "derived_from": str(source), "pairs": sidecar["pairs"],
        "b_values": target.tolist(), "interpolated_b_values": interpolated.tolist(),
        "interpolation": sidecar["interpolation"],
        "note": "Columns extracted by scripts/prepare_protocol_library.py; v5 Monte-Carlo "
                "diagnostic arrays and entry_metadata_json are not carried over.",
    }
    payload["build_metadata_json"] = np.array(json.dumps(build_meta, sort_keys=True))
    return payload, sidecar


def sidecar_path(output: Path) -> Path:
    return output.with_suffix(".json")


def write_outputs(output: Path, payload, sidecar):
    output = Path(output)
    side = sidecar_path(output)
    for target in (output, side):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {target}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, output)
    side.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return side


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Source universal library .npz.")
    parser.add_argument("--output", required=True, help="Output sub-library .npz (must not exist).")
    parser.add_argument("--pairs", nargs="+", required=True, metavar="DELTA,DELTA",
                        help="(delta,Delta) pairs in ms, e.g. 8,19 8,49.")
    parser.add_argument("--b-values", nargs="+", type=float, default=None,
                        help="Target b-values in s/mm^2 (default: the library's own grid). "
                             "Off-grid values are interpolated along b.")
    parser.add_argument("--method", choices=("auto", "log", "linear"), default="auto",
                        help="Interpolation method for off-grid b; 'auto' picks the better "
                             "validated method (default).")
    parser.add_argument("--accept-b-min", type=float, default=ACCEPT_B_MIN,
                        help="Lower b of the leave-one-out acceptance window (default %(default)g).")
    parser.add_argument("--accept-b-max", type=float, default=ACCEPT_B_MAX,
                        help="Upper b of the leave-one-out acceptance window (default %(default)g).")
    parser.add_argument("--max-p99-error", type=float, default=ACCEPT_P99_ABS_ERROR,
                        help="Required p99 |error| in S/S0 inside the window (default %(default)g).")
    parser.add_argument("--note", default=None,
                        help="Free text stored verbatim in the JSON sidecar.")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Skip leave-one-out validation (method defaults to log).")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    source, output = Path(args.input), Path(args.output)
    if not source.exists():
        raise SystemExit(f"input library is missing: {source}")
    for target in (output, sidecar_path(output)):
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing output: {target}")
    try:
        payload, sidecar = build_sublibrary(
            source, parse_pairs(args.pairs), args.b_values, args.method,
            validate=not args.skip_validation, accept_b_min=args.accept_b_min,
            accept_b_max=args.accept_b_max, max_p99=args.max_p99_error,
            note=args.note)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}")
    side = write_outputs(output, payload, sidecar)
    interp = sidecar["interpolation"]
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB): {sidecar['n_entries']} entries x "
          f"{sidecar['n_columns']} columns "
          f"({len(sidecar['pairs'])} pairs x {len(sidecar['target_b_values'])} b)")
    print(f"interpolated b: {sidecar['interpolated_b_values']}"
          + (f" via {interp['method']}" if interp else ""))
    print(f"sidecar: {side}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
