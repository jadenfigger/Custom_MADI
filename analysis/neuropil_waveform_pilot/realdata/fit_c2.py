"""Neuropil-model fits of Connectome 2.0 (ds006181 sub-01, preprocessed; delta 6 ms, Delta 13/30 ms, 9 shells).

Needs the Sol run on the real C2 shells (sol/run_neuropil_pilot.sbatch c2real), merged with
  python -m analysis.neuropil_waveform_pilot.sol.merge_neuropil_pilot \
      --shard-dir analysis/neuropil_waveform_pilot/data/shards_c2real --out-dir analysis/neuropil_waveform_pilot/data/c2real
Steps: (1) surrogate for the 9 C2 columns, same recipe as Stage 2 (noise-whitened PCA, rank by the MC-noise rule,
ARD GP per PC, 5-fold CV reported in sigma_m units); (2) 2^19-entry library; (3) voxelwise library posterior with the
CDMD settings (sigma_m 0.010934, S0 free; shells already normalised by each run's own mean b0); outputs in the CDMD layout under
outputs/realdata/c2/<sub>/ so figures_cdmd.py --dataset c2 can plot them.

  python -m analysis.neuropil_waveform_pilot.realdata.fit_c2 [--separate]
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import qmc

from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F
from analysis.neuropil_waveform_pilot.stage2 import common as C

MERGED = C.PILOT / "data" / "c2real" / "neuropil_pilot_merged.npz"
OUT = C.PILOT / "outputs" / "realdata" / "c2"
WORK = F.ROOT / "analysis" / "post_abstract_strategy" / "work"
SHELLS = [(13, 1500), (13, 2400), (13, 3450), (13, 4750), (13, 6000), (30, 2300), (30, 4250), (30, 6750), (30, 9850)]
SUBSETS = {"A8": np.arange(9), "D13": np.arange(5), "D30": np.arange(5, 9)}
# pseudo-FreeSurfer codes so fit_cdmd.save_subject's ROI definitions apply
SEGCODE = dict(cortex=1000, wm=2, deep=10, csf=4)


def build_surrogate():
    path = OUT / "surrogate_c2.pkl"
    if path.exists():
        return C.Surrogate.load(path), json.loads((OUT / "surrogate_c2_validation.json").read_text())
    d = np.load(MERGED, allow_pickle=True)
    labels = [str(x) for x in d["column_labels"]]
    want = ["b0"] + [f"C2real_d6_D{D}_b{b}" for D, b in SHELLS]
    assert labels == want, labels
    TR = np.arange(C.N_SOBOL)
    S = d["S_mean"][TR, 1:]
    cov = C.pooled_mc_cov(d["S_ens"][:, :, 1:], TR)
    Wm, Winv, _ = C.whitening(cov)
    mu = S.mean(0)
    X = (S - mu) @ Wm
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt.T
    lam = sv ** 2 / (len(TR) - 1)
    P = Wm @ V
    nu = np.zeros(V.shape[1])
    for i in TR:
        E = d["S_ens"][i, :, 1:].astype(float)
        Ec = (E - E.mean(0)) @ P
        nu += (Ec ** 2).sum(0) / (E.shape[0] - 1) / E.shape[0]
    nu /= len(TR)
    snr = (lam - nu) / nu
    rank = int(np.argmax(snr < 1.0)) if np.any(snr < 1.0) else V.shape[1]
    xt = C.to_unit(d["theta"][TR])
    t = time.time()
    gp, kernels = C.fit_gps(xt, X @ V[:, :rank], n_restarts=1)
    sur = C.Surrogate(mu, Wm, Winv, V, gp, np.ascontiguousarray(xt), rank, dict(n_train=len(TR), fit_seconds=time.time() - t))
    fold = np.random.default_rng(20261204).permutation(len(TR)) % 5
    S_cv = np.zeros_like(d["S_mean"][TR])
    for f in range(5):
        tr, te = TR[fold != f], TR[fold == f]
        m_ = d["S_mean"][tr, 1:].mean(0)
        gpf, _ = C.fit_gps(xt[fold != f], (d["S_mean"][tr, 1:] - m_) @ Wm @ V[:, :rank], kernels=kernels)
        S_cv[te] = C.Surrogate(m_, Wm, Winv, V, gpf, np.ascontiguousarray(xt[fold != f]), rank, {}).predict(d["theta"][te])
    z = np.abs(S_cv - d["S_mean"][TR])[:, 1:] / F.SIGMA_M
    val = dict(rank=rank, lambda_=lam, nu_ens=nu, cv_median_abs_dS_over_sigma_m=float(np.median(z)),
               cv_p95_abs_dS_over_sigma_m=float(np.percentile(z, 95)), cv_max_abs_dS_over_sigma_m=float(z.max()),
               mc_se_median_over_sigma_m=float(np.median(d["S_se"][TR, 1:]) / F.SIGMA_M))
    OUT.mkdir(parents=True, exist_ok=True)
    sur.save(path)
    (OUT / "surrogate_c2_validation.json").write_text(json.dumps(C.jsonable(val), indent=1))
    return sur, val


def build_bank(sur):
    path = OUT / "bank_c2_2p19.npz"
    if path.exists():
        z = np.load(path)
        return z["theta"], z["S"]
    u = qmc.Sobol(5, scramble=True, seed=F.SEED).random_base2(19)
    th = C.LO + u * C.SPAN
    S = np.concatenate([sur.predict(th[s:s + 2 ** 17])[:, 1:] for s in range(0, th.shape[0], 2 ** 17)]).astype(np.float32)
    np.savez(path, theta=th.astype(np.float32), S=S)
    return th.astype(np.float32), S


def load_c2(sub="sub-01"):
    z = np.load(WORK / "c2pre_sub-01_maps.npz")
    an = np.load(WORK / "c2pre_sub-01_anat_gm.npz")
    sh = [tuple(x) for x in z["shells"].tolist()]
    idx = [sh.index((float(D), float(b))) for D, b in SHELLS]
    b0 = z["b0"].astype(np.float64)
    mask = an["mask"] & (b0 > 0)
    Y = np.stack([z["mean"][i][mask] for i in idx], 1).astype(np.float64)  # already S / b0 of each run
    ok = np.all(np.isfinite(Y), 1)
    mask[mask] = ok
    seg = np.zeros(mask.shape, np.int32)
    for k, code in SEGCODE.items():
        seg[an[k]] = code
    return Y[ok], mask, seg, z["affine"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--separate", action="store_true")
    a = ap.parse_args()
    sur, val = build_surrogate()
    print(f"[c2 surrogate] rank {val['rank']}, CV |dS| median {val['cv_median_abs_dS_over_sigma_m']:.3f} "
          f"p95 {val['cv_p95_abs_dS_over_sigma_m']:.3f} sigma_m", flush=True)
    TH, S = build_bank(sur)
    F.N_USED = TH.shape[0]
    F.OUT = OUT
    F.SHELLS = [(D, b, -1) for D, b in SHELLS]
    sub = "sub-01"
    Y, mask, seg, aff = load_c2(sub)
    print(f"[{sub}] {Y.shape[0]} voxels", flush=True)
    fits = {"A8": F.fit(Y, TH, S, SUBSETS["A8"])}
    if a.separate:
        for k in ("D13", "D30"):
            fits[k] = F.fit(Y, TH, S, SUBSETS[k])
    summ = F.save_subject(sub, mask, seg, aff, Y, fits)
    g = summ["rois"].get("cortical_GM", {})
    print(f"[{sub}] cortical GM: " + ", ".join(f"{p} {g['median_post_mean'][p]:.3g}" for p in C.PARAMS)
          + f" | chi2 {g['median_chi2_A8']:.1f}", flush=True)


if __name__ == "__main__":
    main()
