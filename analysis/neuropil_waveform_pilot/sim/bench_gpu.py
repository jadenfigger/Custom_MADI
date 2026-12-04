"""GPU walker benchmark at production settings (ts=1 us, full 340 ms, real or dummy encoding).

Usage: python -m analysis.neuropil_waveform_pilot.sim.bench_gpu [--n-walkers 12500] [--n-batch 4] [--dummy]
Prints walker-steps/s and the projected per-point time for 16 ensembles x 12,500 walkers.
"""
import argparse
import json
import time
from pathlib import Path

from numba import cuda

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn

ENC = Path(__file__).resolve().parent / "encodings" / "encodings.npz"
THETAS = {"cortical_GM": (0.70, 0.25, 6.0, 0.020, 2.0), "deep_WM": (0.80, 0.03, 4.0, 0.010, 2.3),
          "glioma_core": (0.85, 0.90, 7.0, 0.030, 1.8), "free_water": (0.0, 0.0, 6.0, 0.0, 2.0)}


def load_enc(dummy):
    if dummy or not ENC.exists():
        return wn.make_dummy_encoding(60, 200), "dummy"
    from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet
    return EncodingSet.from_npz(ENC), "encodings.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-walkers", type=int, default=12500)
    ap.add_argument("--n-batch", type=int, default=4)
    ap.add_argument("--ts-us", type=float, default=1.0)
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    assert cuda.is_available()
    ts = a.ts_us * 1e-3
    enc, src = load_enc(a.dummy)
    wn.run_walkers(THETAS["cortical_GM"], enc, 0, 256, 1, ts, "gpu", full_duration=True)  # compile
    res = {"gpu": cuda.get_current_device().name.decode() if isinstance(cuda.get_current_device().name, bytes)
           else str(cuda.get_current_device().name), "encoding": src, "ts_us": a.ts_us, "points": {}}
    steps_per_walker = wn.N_STRIDES * round(wn.H_STRIDE / ts)
    for name, th in THETAS.items():
        t = time.time()
        wn.run_walkers(th, enc, 0, a.n_walkers, 1, ts, "gpu", full_duration=True, n_batch=a.n_batch)
        cuda.synchronize()
        dt = time.time() - t
        rate = a.n_walkers * a.n_batch * steps_per_walker / dt
        per_point = 16 * 12500 * steps_per_walker / rate
        res["points"][name] = {"seconds": dt, "steps_per_s": rate, "projected_s_per_point_16x12500": per_point}
        print(f"{name:12s} {a.n_batch}x{a.n_walkers} walkers x {wn.N_STRIDES * wn.H_STRIDE:.0f} ms: {dt:6.1f} s, "
              f"{rate / 1e6:7.1f} Msteps/s -> {per_point:7.0f} s/point (16x12500)", flush=True)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
