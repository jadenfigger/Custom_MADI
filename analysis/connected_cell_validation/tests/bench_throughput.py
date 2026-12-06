"""Throughput benchmark (python tests/bench_throughput.py [n_walkers_cpu n_walkers_gpu])."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _toy as T  # noqa: E402
from ccv import engine  # noqa: E402


def cases(n):
    rs = np.random.default_rng(0)
    out = {}
    out["free"] = lambda dev, kw: engine.run_batch(None, None, None, None, None, None, np.zeros((n, 3)), None, 3.0,
                                                   0.01, 1, 0, dev, mode="free", **kw)
    gs = T.build([T.sphere_row((0, 0, 0), 6.0)])
    out["sphere_R6"] = lambda dev, kw: T.run(gs, np.zeros((n, 3)), np.zeros(n, np.int64), 3.0, 0.01, 1, 0, dev, **kw)
    g6 = T.radial_cell(6)
    X, p0, _ = T.sample_union(g6["prims"], n, rs)
    out["soma+6proc"] = lambda dev, kw: T.run(g6, X, p0, 3.0, 0.01, 1, 0, dev, **kw)
    X0 = rs.uniform(0, 6, (n, 3))
    out["lattice"] = lambda dev, kw: engine.run_batch(None, None, None, None, None, None, X0, None, 3.0, 0.01, 1, 0,
                                                      dev, mode="lattice", lattice=(2.0, 6.0), p_cross=0.3, **kw)
    return out


if __name__ == "__main__":
    ncpu = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    ngpu = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    from numba import cuda
    for dev, n in (("cpu", ncpu), ("gpu", ngpu)):
        if dev == "gpu" and not cuda.is_available():
            continue
        kw = {"max_steps_per_launch": 200} if dev == "gpu" else {}
        for name, f in cases(n).items():
            f(dev, kw)  # warm-up (compile)
            t = time.time()
            r = f(dev, kw)
            dt = time.time() - t
            print(f"{dev} {name:12s} n={n} {n * r.n_steps / dt / 1e6:8.1f} M walker-steps/s ({dt:.1f}s)", flush=True)
