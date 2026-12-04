"""Validate the likelihood-ratio (score-function) dS/dkappa against independent references.

python -m analysis.neuropil_waveform_pilot.sim.diag_score_kappa [--n-ens 16] [--n-walkers 2500] [--dk 0.005]

1. E[score] = 0 at every snapshot slot (a wrong score coefficient shows up as a non-zero mean).
2. b = 0 column: dS/dkappa = 0 exactly.
3. Common-random-number central finite difference (S(k+dk) - S(k-dk)) / 2dk, paired per ensemble, at a GM-like
   and a soma-dominated point; z = (score - FD) / combined SE per column.
4. phi_soma = 0, axis_mode='memory': score vs the analytic kappa-derivative of SMEX (nexi_model.smex_signal).
Writes outputs/diag_score_kappa.json. Used by tests/test_score_kappa.py.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parents[1]
ENC = EncodingSet.from_npz(PILOT / "sim" / "encodings" / "encodings.npz")
COLS = ENC.columns
B = np.array([float(c.get("b_total") or 0.0) for c in COLS])

POINTS = {"GM_like": (0.70, 0.25, 6.0, 0.020, 2.0), "soma_rich": (0.80, 0.80, 4.0, 0.030, 2.0)}
SMEX_THETA = (0.60, 0.0, 6.0, 0.010, 2.2)


def _run(theta, a, seed, axis_mode="fresh"):
    return wn.run_point(theta, ENC, a.n_ens, a.n_walkers, seed, device=a.device, axis_mode=axis_mode,
                        full_duration=True)


def _cmp(score, score_se, ref, ref_se, mask):
    se = np.sqrt(score_se ** 2 + ref_se ** 2)
    z = (score - ref)[mask] / se[mask]
    rel = np.abs(score - ref)[mask] / np.maximum(np.abs(ref[mask]), 1e-12)
    big = np.abs(ref[mask]) > 4 * ref_se[mask] if np.any(ref_se[mask] > 0) else np.abs(ref[mask]) > 0.05
    return dict(n=int(mask.sum()), max_abs_z=float(np.max(np.abs(z))), median_abs_z=float(np.median(np.abs(z))),
                mean_z=float(np.mean(z)), frac_abs_z_gt_3=float(np.mean(np.abs(z) > 3)),
                median_rel_err_where_resolved=float(np.median(rel[big])) if np.any(big) else None,
                n_resolved=int(np.sum(big)), median_score_se=float(np.median(score_se[mask])),
                max_abs_ref=float(np.max(np.abs(ref[mask]))))


def score_zero_mean(r):
    z = r["score_mean"] / np.where(r["score_se"] > 0, r["score_se"], np.inf)
    return dict(n_slots=int(z.size), max_abs_z=float(np.max(np.abs(z))), mean_z=float(np.mean(z)))


def crn_fd(theta, a, seed=4242):
    th = np.array(theta, float)
    base = _run(th, a, seed)
    tp_, tm_ = th.copy(), th.copy()
    tp_[3] += a.dk
    tm_[3] -= a.dk
    rp, rm = _run(tp_, a, seed), _run(tm_, a, seed)
    fd_ens = (rp["S_ens"] - rm["S_ens"]) / (2 * a.dk)
    fd = fd_ens.mean(0)
    fd_se = fd_ens.std(0, ddof=1) / math.sqrt(a.n_ens)
    # curvature (bias of the central FD is dk^2/6 S''' ; S'' reported as a scale)
    d2 = ((rp["S_ens"] + rm["S_ens"] - 2 * base["S_ens"]) / a.dk ** 2).mean(0)
    mask = B > 0
    out = dict(theta=list(map(float, th)), dk=a.dk, score_zero_mean=score_zero_mean(base),
               b0_dSdk=float(abs(base["dSdk_mean"][0])),
               vs_fd=_cmp(base["dSdk_mean"], base["dSdk_se"], fd, fd_se, mask),
               fd_se_over_score_se=float(np.median(fd_se[mask] / base["dSdk_se"][mask])),
               median_abs_S2=float(np.median(np.abs(d2[mask]))))
    worst = np.argsort(-np.abs((base["dSdk_mean"] - fd) / np.sqrt(base["dSdk_se"] ** 2 + fd_se ** 2 + 1e-30)))[:5]
    out["worst"] = [dict(label=COLS[i]["label"], score=float(base["dSdk_mean"][i]), score_se=float(base["dSdk_se"][i]),
                         fd=float(fd[i]), fd_se=float(fd_se[i])) for i in worst]
    return out


def smex_dk(theta, cols_idx, h=1e-5):
    sys.path.insert(0, str(REPO / "analysis" / "cdmd_cohort" / "nexi_comparison"))
    import nexi_model as nm
    v_i, _, _, kappa, D_i = theta
    De = 3.0 / (1.0 + 0.8 * v_i)

    def S(k):
        tex = (1.0 - v_i) / (k * 2.0 / 0.5)
        return np.array([nm.smex_signal(tex, D_i, De, v_i, np.array([B[i] / 1000.0]),
                                        np.array([float(COLS[i]["Delta"])]), float(COLS[i]["delta"]),
                                        nm.XI, nm.WXI, 64)[0] for i in cols_idx])
    return (S(kappa + h) - S(kappa - h)) / (2 * h)


def smex_check(a, seed=777):
    ii = [i for i, c in enumerate(COLS) if c["shape_type"] == "PGSE" and B[i] > 0]
    r = _run(SMEX_THETA, a, seed, axis_mode="memory")
    ref = smex_dk(SMEX_THETA, ii)
    sc, se = r["dSdk_mean"][ii], r["dSdk_se"][ii]
    out = dict(theta=SMEX_THETA, score_zero_mean=score_zero_mean(r),
               vs_smex=_cmp(sc, se, ref, np.zeros_like(ref), np.ones(len(ii), bool)))
    out["vs_smex"]["max_abs_diff"] = float(np.max(np.abs(sc - ref)))
    out["worst"] = [dict(label=COLS[ii[j]]["label"], score=float(sc[j]), se=float(se[j]), smex=float(ref[j]))
                    for j in np.argsort(-np.abs((sc - ref) / se))[:5]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ens", type=int, default=16)
    ap.add_argument("--n-walkers", type=int, default=2500)
    ap.add_argument("--dk", type=float, default=0.005)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--which", default="fd,smex")
    a = ap.parse_args(argv)
    res = dict(n_ens=a.n_ens, n_walkers=a.n_walkers)
    if "fd" in a.which:
        for name, th in POINTS.items():
            res[f"crn_fd_{name}"] = crn_fd(th, a)
            print(name, json.dumps(res[f"crn_fd_{name}"], indent=1, default=float), flush=True)
    if "smex" in a.which:
        res["smex"] = smex_check(a)
        print(json.dumps(res["smex"], indent=1, default=float), flush=True)
    out = PILOT / "outputs" / "diag_score_kappa.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    main()
