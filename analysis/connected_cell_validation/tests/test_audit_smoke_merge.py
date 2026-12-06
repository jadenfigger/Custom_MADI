"""Role 4 audit: independent recomputation from the PREFLIGHT smoke merge (local_cache/smoke/pre_merged.npz).
Smoke numbers are not production results; they only exercise the recomputation code."""
import json
import math
import os
import sys

import numpy as np
import pytest
from scipy import integrate, special

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "local_cache", "smoke", "pre_merged.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(PATH), reason="no smoke merge")

PAIRS = [(8, 19), (8, 49), (6, 13), (6, 30), (8, 13), (8, 30), (6, 19), (6, 49)]


def _z():
    return np.load(PATH, allow_pickle=False)


def test_locality_bound_recomputed():
    z = _z()
    rid = "pre_loc_extent_d7p5_D3"
    g = lambda n: z[f"{rid}__{n}"]
    N = int(g("n_walkers").sum())
    P_enc = g("enc_count").sum(0) / N
    dS = g("dS_powder").mean(0)                                     # (8, 32)
    assert int(g("identity_violations").sum()) == 0
    assert np.all(np.abs(dS) <= 2.0 * P_enc[:, None])
    # tighter than the preregistered bound: |sinc difference| <= 2 only for the encountered walkers;
    # diverged walkers cannot exceed the encounters
    assert np.all(g("diverged") <= g("enc_count"))
    assert np.all(g("absdS_powder").mean(0) <= 2.0 * (g("diverged").sum(0) / N)[:, None] + 1e-12)
    print("max |dS|/(2 P_enc) =", float((np.abs(dS) / (2 * P_enc[:, None])).max()))


def test_locality_Penc_matches_first_passage_with_overlap_offset():
    """P_enc from the smoke run vs independent 1-D first passage erfc(x / sqrt(4 D T)) averaged over the
    window [26, 28]: agreement needs the first-touch point at d_enc + 2 r_p (the overlap depth), not d_enc."""
    z = _z()
    rid = "pre_loc_extent_d7p5_D3"
    N = int(z[f"{rid}__n_walkers"].sum())
    P = z[f"{rid}__enc_count"].sum(0) / N
    D = 3.0

    def model(off):
        out = []
        for d, Dl in PAIRS:
            T = d + Dl
            f = lambda x0: special.erfc((28 + 7.5 + off - x0) / math.sqrt(4 * D * T))
            out.append(integrate.quad(f, 26, 28)[0] / 2)
        return np.array(out)

    se = math.sqrt(0.25 / N)
    assert np.all(np.abs(P - model(2.0)) < 4 * se)        # offset 2 r_p = 2 um: consistent
    assert np.all(np.abs(P - model(0.0)) > 10 * se)       # nominal d_enc: clearly inconsistent


def test_lattice_rates_recomputed():
    z = _z()
    rid = "pre_lat_k30_D3"
    t = z[f"{rid}__lattice_tallies"].sum(0)
    names = ["proposals", "cross_out_accepted", "cross_in_accepted", "double_cross_accepted",
             "attempt_out_rejected", "attempt_in_rejected", "double_cross_rejected", "steps_inside",
             "steps_outside", "n_start_inside"]
    td = dict(zip(names, map(int, t)))
    meta = json.loads(str(z[f"{rid}__meta_json"]))["info"]
    ts = meta["ts_ms"]
    k_phys = td["cross_out_accepted"] / (td["steps_inside"] * ts) * 1e3         # s^-1
    se = k_phys / math.sqrt(td["cross_out_accepted"])
    assert abs(k_phys - 30.0) < 4 * se + 0.02 * 30
    # MADI I Eq. 5 label recomputed from the p actually used
    R, D = meta["R"], 3.0
    label = meta["p_cross"] * math.sqrt(D / (6 * ts)) * 3.0 / R * 1e3
    assert abs(label - meta["k_eq5_label_s"]) < 1e-9
    assert td["proposals"] == td["steps_inside"] + td["steps_outside"]
    # empirical exit-attempt probability per inside step vs the independent planar estimate
    sigma = math.sqrt(2 * D * ts)
    I_emp = (td["cross_out_accepted"] + td["attempt_out_rejected"]) / td["steps_inside"]
    I_planar = (3.0 / R) * sigma / math.sqrt(2 * math.pi)
    assert abs(I_emp / I_planar - 1) < 0.01              # curvature correction is O(sigma/R) ~ 1%
    # equal in/out accepted crossings (steady state)
    assert abs(td["cross_out_accepted"] - td["cross_in_accepted"]) < 5 * math.sqrt(td["cross_out_accepted"] * 2)
    print("k_phys", k_phys, "+-", se, "label", label, "ratio phys/label", k_phys / label)
