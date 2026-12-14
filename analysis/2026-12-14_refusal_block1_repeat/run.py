"""Local one-step smoke or a single PI-approved block. Never resume a partial block."""
import argparse
from dataclasses import replace
import json
import sys
import time

import numpy as np
import psutil

from design import C, HERE, ROOT, cases, geometries, inputs

sys.path.insert(0, str(ROOT))
from madi import walker_gpu as w
from madi.config import SimConfig
from madi.ensemble import create_ensemble


class TimedKernel:
    """Time the original kernel after compilation, without a warm-up launch."""
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        def invoke(*args):
            kernel = self.kernel.specialize(*args)
            start, end = w.cuda.event(), w.cuda.event()
            free, total = w.cuda.current_context().get_memory_info()
            self.device_used = int(total - free)
            start.record()
            kernel[grid](*args)
            end.record()
            end.synchronize()
            self.ms = float(start.elapsed_time(end))
        return invoke


def configuration(dt, smoke=False):
    cfg = SimConfig(n_walkers=C["walkers"], n_ensembles=1, ts=dt, T_max_ms=57.,
                    small_deltas=[8], big_deltas=[19, 49], classifier_mode="exact_cached")
    if smoke:
        cfg = replace(cfg, T_max_ms=dt, h_ms=dt, small_deltas=[], big_deltas=[])
    cfg.assert_grid_alignment()
    return cfg


def run(smoke):
    start = time.perf_counter()
    jobs = cases()
    if smoke:
        jobs = [(177, 60, min(C["steps_ms"]))]
    else:
        for path in (HERE / "prereg.md", HERE / "config/design.json"):
            if path.stat().st_mode & 0o222:
                raise RuntimeError("Lock design before launch")
    nodes = geometries()
    hashes = inputs()
    out = HERE / "raw" / ("smoke" if smoke else "repeat")
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2))
    timer = TimedKernel(w._walk_kernel)
    old = None
    for i, (node, rate, dt) in enumerate(jobs):
        tick = time.perf_counter()
        rho, vol, vi, pp60 = nodes[node]
        if node != old:
            ens = create_ensemble(rho, vol, configuration(.001), seed=C["layout_base"] + node)
            old = node
        cfg = configuration(dt, smoke)
        expected = pp60 * rate / 60 * np.sqrt(dt / .001)
        pp = w.kio_to_pp(rate, ens.mean_AV, cfg)
        if abs(expected - pp) > 1e-12 or abs(ens.vi - vi) > C["packing_gap"]:
            raise RuntimeError("Calibration or packing mismatch")
        stem = out / f"{i:02}"
        stem.with_suffix(".started").touch(exist_ok=False)
        w._walk_kernel = timer
        try:
            y, escapes, info = w.run_walk_Y(
                ens, rate, cfg, seed=C["walk_base"] + node, verbose=False,
                classifier="exact_cached", return_telemetry=True, use_gpu=True)
        finally:
            w._walk_kernel = timer.kernel
        np.savez(stem.with_suffix(".npz"), y=y, occupancy=info["occupancy_counts"],
                 node=node, rate=rate, dt=dt, pp=info["pp"], escapes=escapes,
                 vi=ens.vi, rho=ens.rho, volume=ens.V, av=ens.mean_AV,
                 point_se=ens.geometry.realised_vi_se, spatial_se=ens.geometry.realised_vi_spatial_se)
        stats = dict(seconds=time.perf_counter()-tick, elapsed=time.perf_counter()-start,
                     kernel_ms=timer.ms, device_used=timer.device_used,
                     peak_host=psutil.Process().memory_info().peak_wset)
        stem.with_suffix(".json").write_text(json.dumps(stats))
        print(i+1, node, rate, dt, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "approved-repeat"])
    run(parser.parse_args().mode == "smoke")
