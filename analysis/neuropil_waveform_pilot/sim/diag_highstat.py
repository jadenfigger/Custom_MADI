"""High-statistics diagnostics at production walker counts (16 x 12,500) on the real encoding set.

python -m analysis.neuropil_waveform_pilot.sim.diag_highstat [--which fw,eq] [--n-walkers 12500]
fw: free water on all columns vs exp(-b D0); eq: b=0 equilibrium occupancy for a fast-exchange GM-like point.
Writes outputs/diag_highstat_<which>.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet

PILOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="fw,eq")
    ap.add_argument("--n-ens", type=int, default=16)
    ap.add_argument("--n-walkers", type=int, default=12500)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    enc = EncodingSet.from_npz(PILOT / "sim" / "encodings" / "encodings.npz")
    out = {}
    if "fw" in a.which:
        r = wn.run_point((0.0, 0.0, 6.0, 0.0, 2.0), enc, a.n_ens, a.n_walkers, a.seed, device="gpu", full_duration=True)
        pred = np.array([math.exp(-float(c.get("b_total") or 0) / 1000 * 3.0) for c in enc.columns])
        z = (r["S_mean"] - pred) / np.maximum(r["S_se"].astype(float), 1e-12)
        dS = r["S_mean"] - pred
        out["fw"] = dict(n_cols=len(pred), max_abs_z=float(np.abs(z).max()), n_over_3=int((np.abs(z) > 3).sum()),
                         mean_z=float(z[1:].mean()), max_abs_dS=float(np.abs(dS).max()), mean_dS=float(dS[1:].mean()),
                         runtime_s=r["runtime_s"],
                         worst=[(enc.columns[i]["label"], float(dS[i]), float(z[i])) for i in np.argsort(-np.abs(z))[:8]])
        print(json.dumps(out["fw"], indent=1), flush=True)
    if "eq" in a.which:
        th = (0.7, 0.25, 6.0, 0.06, 2.0)
        sub = dict(shapes=enc.shapes[:1] * 0, col_ngroups=enc.col_ngroups[:1], term_shape=enc.term_shape[:1] * 0,
                   term_G=enc.term_G[:1] * 0, term_n=enc.term_n[:1])
        r = wn.run_point(th, sub, a.n_ens, a.n_walkers, a.seed + 1, device="gpu", full_duration=True)
        tp = r["tissue"]
        target = np.array([tp["f_e"], tp["f_s"], tp["f_n"]])[:, None]
        z = (r["occ_mean"] - target) / r["occ_se"]
        dev = r["occ_mean"] - target
        n_tot = a.n_ens * a.n_walkers
        se_binom = np.sqrt(target * (1 - target) / n_tot)
        zb = dev / se_binom
        emp_over_binom = (r["occ_se"] / se_binom).mean(axis=1)
        slope = [float(np.polyfit(np.arange(dev.shape[1]) * 10.0, dev[k], 1)[0]) for k in range(3)]
        out["eq"] = dict(theta=th, max_abs_z_binomial=float(np.max(np.abs(zb))),
                         n_over_2p5_binomial=int(np.sum(np.abs(zb) > 2.5)),
                         argmax_binomial=[int(v) for v in np.unravel_index(np.argmax(np.abs(zb)), zb.shape)],
                         z_time_avg_binomial=(dev.mean(1) / (se_binom[:, 0] / math.sqrt(dev.shape[1]))).tolist(),
                         ensemble_se_over_binomial_se=emp_over_binom.tolist(),
                         argmax_ensemble=[int(v) for v in np.unravel_index(np.nanargmax(np.abs(z)), z.shape)],
                         max_abs_z=float(np.nanmax(np.abs(z))), n_over_2p5=int(np.sum(np.abs(z) > 2.5)),
                         n_values=int(np.isfinite(z).sum()), mean_dev=dev.mean(1).tolist(),
                         occ_t_end=r["occ_mean"][:, -1].tolist(), target=target.ravel().tolist(),
                         drift_per_ms=slope, k_real=r["k_real"].tolist(), runtime_s=r["runtime_s"])
        print(json.dumps(out["eq"], indent=1), flush=True)
    (PILOT / "outputs" / f"diag_highstat_{a.which.replace(',', '_')}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
