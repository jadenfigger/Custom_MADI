"""Time-step sensitivity: cortical-GM archetype at ts = 1.0 us vs 0.5 us on all 152 columns (16 ens x 2500 walkers).

python -m analysis.neuropil_waveform_pilot.sim.diag_timestep -> outputs/diag_timestep.json
"""
import json
from pathlib import Path

import numpy as np

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet

PILOT = Path(__file__).resolve().parents[1]


def main(n_ens=16, n_w=2500):
    enc = EncodingSet.from_npz(PILOT / "sim" / "encodings" / "encodings.npz")
    th = (0.70, 0.25, 6.0, 0.020, 2.0)
    res = {ts: wn.run_point(th, enc, n_ens, n_w, 9090, ts=ts * 1e-3, device="gpu", full_duration=True) for ts in (1.0, 0.5)}
    a, b = res[1.0], res[0.5]
    d = b["S_mean"] - a["S_mean"]
    se = np.sqrt(a["S_se"].astype(float) ** 2 + b["S_se"].astype(float) ** 2)
    z = d[1:] / se[1:]
    fams = sorted({c["family"] for c in enc.columns[1:]})
    per = {}
    for f in fams:
        ii = [i for i, c in enumerate(enc.columns) if c["family"] == f]
        per[f] = dict(max_abs_dS=float(np.abs(d[ii]).max()), mean_dS=float(d[ii].mean()), max_abs_z=float(np.abs(d[ii] / se[ii]).max()))
    out = dict(theta=th, n_ens=n_ens, n_walkers=n_w, max_abs_dS=float(np.abs(d).max()), mean_dS=float(d[1:].mean()),
               max_abs_z=float(np.abs(z).max()), n_over_3=int((np.abs(z) > 3).sum()), per_family=per,
               k_real_1us=a["k_real"].tolist(), k_real_05us=b["k_real"].tolist(),
               runtime_s={"1.0": a["runtime_s"], "0.5": b["runtime_s"]})
    (PILOT / "outputs" / "diag_timestep.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
