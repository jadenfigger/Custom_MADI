"""Local delta-fixed column cache for the A-optimal exact-N design mode.

The WSL substrate is read ONCE (contiguous column blocks, not fancy column
gathers) and the needed (signal, J, Var(J)) arrays for the complete-stencil
nodes are written to a local, git-ignored .npz.  Nothing here recomputes
derivatives: the stored Phase-1 k=1 float32 J and the Phase-2 endpoint-only
derivative variance (authoritative `derivative_variance`) are used verbatim.

    python -m analysis.adaptive_protocol.aopt_data --build
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .core import AXES, PARAMS, REPO, Substrate
from madi.fisher_crlb import derivative_variance, require_columns

DEFAULT_CONFIG = Path(__file__).with_name("config_aopt_delta4.json")
SCHEMA = "aopt-delta-cache-v1"


def cache_path(config) -> Path:
    path = Path(config["cache"]["path"])
    return path if path.is_absolute() else REPO / path


def build_cache(config, log=print):
    t0 = time.perf_counter()
    sub_cfg = {"library": config["library"], "runs": config["runs"],
               "nodes": {"k_io_values": None, "indices": None, "requested_node": [250000, 4, 20]}}
    source = Substrate(sub_cfg)
    delta = float(config["candidates"]["delta_ms"])
    cols = source.columns
    ids = np.flatnonzero((cols[:, 0] == delta) & (cols[:, 2] > 0))
    b_ok = set(config["candidates"]["b_values_s_mm2"])
    ids = ids[np.isin(cols[ids, 2], list(b_ok))]
    positions = require_columns(source.domain, ids, "aopt delta cache", *cols.T)
    lo, hi = int(positions.min()), int(positions.max()) + 1
    nodes = source.node_ids
    table = source.table
    centre = table["centre"][nodes]
    log(f"[cache] {len(ids)} columns (delta={delta:g} ms), {len(nodes)} nodes; "
        f"stored block [{lo},{hi}) loaded in {time.perf_counter()-t0:.1f}s", flush=True)
    rel = positions - lo

    j = np.empty((len(ids), len(nodes), 3), np.float32)
    for k, p in enumerate(PARAMS):
        t = time.perf_counter()
        block = np.asarray(source.jmaps[p][:, lo:hi])            # contiguous column slab, all rows
        rows = table["phase1_rows"][AXES[p]][nodes]
        j[:, :, k] = block[np.ix_(rows, rel)].T
        log(f"[cache] J[{p}] {time.perf_counter()-t:.1f}s", flush=True)
        del block
    t = time.perf_counter()
    vec = np.asarray(source.vectors[lo:hi])
    signal = vec[np.ix_(rel, centre)].astype(np.float32)
    del vec
    var = np.asarray(source.variance[lo:hi])
    varj = np.empty((len(ids), len(nodes), 3), np.float64)
    for k, p in enumerate(PARAMS):
        a = var[np.ix_(rel, table[f"minus_{AXES[p]}"][nodes])]
        b = var[np.ix_(rel, table[f"plus_{AXES[p]}"][nodes])]
        varj[:, :, k] = derivative_variance(a, b, None, None, table[f"step_{AXES[p]}"][nodes][None, :],
                                            source.n_ensembles)
    del var
    log(f"[cache] signal/varj {time.perf_counter()-t:.1f}s", flush=True)
    if not (np.all(np.isfinite(j)) and np.all(np.isfinite(signal)) and np.all(np.isfinite(varj)) and np.all(varj >= 0)):
        raise ValueError("Nonfinite stored signal/J or invalid derivative variance")
    out = cache_path(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, schema=SCHEMA, full_ids=ids, columns=cols[ids], gradient=source.gradient[ids],
             signal=signal, J=j, varj=varj, node_ids=nodes, node_params=np.stack(
                 [table["rho"][nodes], table["V"][nodes], table["kio"][nodes]], axis=1),
             node_index=table["nodes"][nodes], kref=source.kref, n_ensembles=source.n_ensembles,
             substrate_fingerprint=source.fingerprint)
    tmp.replace(out)
    log(f"[cache] wrote {out} ({out.stat().st_size/1e6:.0f} MB) total {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def load_cache(config):
    with np.load(cache_path(config), allow_pickle=False) as d:
        if str(d["schema"]) != SCHEMA:
            raise ValueError("Unexpected cache schema")
        return {k: d[k] for k in d.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.build:
        build_cache(cfg)
