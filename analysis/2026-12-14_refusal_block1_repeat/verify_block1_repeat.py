"""Rebuild PGSE vectors and operational checks from raw position integrals."""
import json
import sys

import numpy as np

from design import C, HERE, REF, cases, digest, geometries, inputs


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signals(y):
    delta = np.array(C["Delta"])
    q = np.sqrt(np.array(C["b"]) * .001 / (delta - 8/3))
    phase = (y[:, delta+8] - y[:, delta] - y[:, [8]]) * (q/8)[None, :, None]
    return np.cos(phase).mean(axis=(0, 2))


def verify(smoke):
    folder = HERE / "raw" / ("smoke" if smoke else "repeat")
    jobs = [(177, 60, .0005)] if smoke else cases()
    hashes = inputs()
    require(hashes == json.loads((folder / "inputs.json").read_text()), "input changed")
    for path, sha in hashes.items():
        print(sha, path)
    for file in sorted(folder.iterdir()):
        print(digest(file), file.name)
    for suffix in ("started", "npz", "json"):
        require(len(list(folder.glob("??."+suffix))) == len(jobs), "incomplete schedule")
    nodes = geometries()
    results, stats = {}, []
    with np.load(REF) as ref:
        axis, avs = ref["vi"], ref["mean_A_over_V_norm"]
        require(json.loads(str(ref["metadata_json"]))["mean_estimator"] ==
                "untrimmed_arithmetic_mean_A_over_V", "reference")
    for i, job in enumerate(jobs):
        node, rate, dt = job
        base = folder / f"{i:02}"
        stats.append(json.loads(base.with_suffix(".json").read_text()))
        rho, vol, vi, pp60 = nodes[node]
        target = rho*vol*1e-6
        av = np.interp(target, axis, avs)*(rho*1e-9)**(1/3)
        with np.load(base.with_suffix(".npz")) as a:
            require(tuple(a[k].item() for k in ("node", "rate", "dt")) == job, "case")
            require(abs(a["av"]-av) < 1e-12 and abs(a["pp"]*av*1000*np.sqrt(3/(6*dt))-rate)
                    < 1e-9 and abs(a["pp"]-pp60*rate/60*np.sqrt(dt/.001)) < 1e-12, "Eq5")
            y = a["y"]
            require(y.shape == (4096, 2 if smoke else 58, 3) and np.isfinite(y).all()
                    and not y[:, 0].any() and not a["escapes"], "walk")
            limit = max(.005, 4*a["point_se"], 5*a["spatial_se"])
            require(abs(a["vi"]-target) <= limit and abs(a["vi"]-vi) <= C["packing_gap"], "packing")
            occ = a["occupancy"]/len(y)
            require(occ.shape == (y.shape[1],) and np.all((occ >= 0) & (occ <= 1)), "occupancy")
            drift = float(np.max(abs(occ-occ[0])))
            print(job, "packing/rho/volume/max occupancy drift", float(a["vi"]), float(a["rho"]),
                  float(a["volume"]), drift, "review", drift > C["occupancy_drift"])
            if not smoke:
                results[job] = signals(y)
                print("signals", results[job])
    size = sum(f.stat().st_size for f in folder.iterdir())
    print("elapsed_s host_peak_bytes device_used_at_launch_bytes raw_bytes",
          stats[-1]["elapsed"], max(s["peak_host"] for s in stats),
          max(s["device_used"] for s in stats), size)
    if smoke:
        ms = stats[0]["kernel_ms"]
        steps = sum(round(57/t) for _, _, t in cases())
        print("kernel_ms projected_steps rough_seconds rough_bytes", ms, steps,
              18*stats[0]["elapsed"] + steps*ms/1000,
              18*(size + 56*(4096*3+1)*8))
        return
    for node in C["nodes"]:
        for rate in C["rates"]:
            diff = results[node, rate, .001] - results[node, rate, .0005]
            print(node, rate, "coarse-fine", diff, "review", abs(diff).max() > C["signal_gap"])
    for dt in C["steps_ms"]:
        for rate in C["rates"]:
            u = .85*results[177,rate,dt] + .15*results[236,rate,dt]
            v = .85*results[177,rate,dt] + .15*results[227,rate,dt]
            print(dt, rate, "U-V", u-v)
            if rate == 60:
                u60, v60 = u, v
        print(dt, "U70-U60", u-u60, "U70-V60", u-v60,
              "pure step", results[177,70,dt]-results[177,60,dt])
    block1 = HERE.parent / "2026-12-14_refusal_block1" / "raw" / "block1"
    for i, job in enumerate(cases()):
        with np.load(block1 / f"{i:02}.npz") as a:
            require(tuple(a[k].item() for k in ("node", "rate", "dt")) == job, "block1 case")
            other = signals(a["y"])
        print(job, "repeat-block1", results[job] - other, "max_abs", float(abs(results[job] - other).max()))
    print("Descriptive only. Two blocks give one between-block difference per case; no threshold, "
          "convergence verdict or direction accuracy follows.")


if __name__ == "__main__":
    verify(sys.argv[1:] == ["smoke"])
