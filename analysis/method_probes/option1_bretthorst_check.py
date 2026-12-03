"""Quick feasibility checks for a Bretthorst-style posterior over the MADI library ("option 1").

Read-only with respect to the MADI code: it imports madi / fit_data / the CDMD helpers and changes nothing.
Report: docs/option1_bretthorst_posterior_feasibility.md.

Posteriors compared (all over the same candidate set: v_i 0.40-0.99, no free water, quadrature prior q_i):
  M0      MADI production: fixed S0 (data / own b0), Gaussian, sigma_m = 0.010934 on S/S0.
  M0free  MADI free S0 (bayes_fit fit_s0=True): w ~ q exp(-Q_i / (2 sigma_m^2 S0_i^2)), one S0 for all columns.
  B1      option 1 as briefed: raw b>0 shell means, one S0 for all columns, S0 (uniform) and sigma (Jeffreys)
          integrated out analytically: L_i ~ (s_i.s_i)^(-1/2) Q_i^(-(N-1)/2).
  B2      option 1 done properly for these data: one S0 (the 50 b0 volumes are shared by both Delta, one series,
          one TE), the b0 mean included as a data value, every value weighted by its number of averaged volumes
          (n_dir; 50 for b0): L_i ~ (s~_i.s~_i)^(-1/2) Q~_i^(-(N-1)/2), s~ = sqrt(n_dir) s.
  G2      as B2 but with a known noise SD (per-direction sigma measured from the b0 repeats) instead of the
          Jeffreys integral: L_i ~ prod_b (s~.s~)^(-1/2) exp(-Q~_i / (2 sigma_raw^2)).

Parts: (1) real CDMD GM voxels, sub-001 ses-01 part-real, arms A8_all and A2_D49; (2) synthetic data from off-grid
library entries (the k_io-refined _rhoV2x_k2x entries whose k_io is not a node of _rhoV2x) with known noise, for
credible-interval coverage; (3) Monte Carlo SE of the source library vs the shell noise; (4) timing.

Run from the repo root:  PYTHONUTF8=1 python analysis/option1_bretthorst_check.py
Outputs: analysis/outputs/option1_bretthorst/{results.json, b0_noise_cache.npz}.  Seed 20261027.
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/scripts"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/pi_update"))

import common as C  # noqa: E402
import fit_data as FD  # noqa: E402
import prior_explainer as PE  # noqa: E402
from madi.fitters import bayes_fit, prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

SEED = 20261027
SIGMA_M = 0.010934
SUB, SES = "sub-001", "ses-01"
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
ARMS = {"A8_all": [19, 49], "A2_D49": [49]}
N_VOX = 600
N_SYN = 400
CHUNK = 100
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
LIB_K2X = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x_k2x.npz"
LIB_ORIG = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
LIB_UNIV = REPO / "data/libraries/madi_dense_universal_remediated.npz"
OUT = REPO / "analysis/outputs/option1_bretthorst"
DWI = REPO / "data/subjects/cdmd" / SUB / SES / "dwi"


# ----------------------------------------------------------------------------- data

def n_dir_table():
    """{(Delta, b): number of averaged volumes} from the shell-average sidecars (b0: n_volumes_averaged)."""
    out = {}
    for D in (19, 49):
        js = json.loads((C.PREP / SUB / SES / "dwi" /
                         f"{SUB}_{SES}_part-real_acq-delta{D}_desc-shellavg_dwi.json").read_text())
        out[(D, 0.0)] = js["b0"]["n_volumes_averaged"]
        for sh in js["shells_kept"]:
            out[(D, float(sh["b_s_mm2"]))] = sh["n_directions_averaged"]
    return out


def load_arm(arm, lib_b_values):
    d = C.PREP / SUB / SES / "dwi" / "arms"
    specs = []
    for D in ARMS[arm]:
        stem = d / f"{SUB}_{SES}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
    mask_path, _ = C.seg_files(SUB, SES, "real")
    measured, triples, _aff, mask_idx, shape, extras, _ = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None, return_raw=True)
    return np.asarray(measured, float), extras["raw"], [tuple(map(float, t)) for t in triples], \
        mask_idx, shape, mask_path


def b0_noise(mask_path, mask_idx, shape, rows):
    """Per-direction relative noise SD/S0 from the b0 repeats of the part-real source DWI (median over voxels)."""
    cache = OUT / "b0_noise_cache.npz"
    if cache.is_file():
        z = np.load(cache)
        return {int(k[1:]): float(z[k]) for k in z.files}
    import nibabel as nib
    img = nib.load(str(DWI / f"{SUB}_{SES}_part-real_dwi.nii.gz"))
    bval = np.loadtxt(DWI / f"{SUB}_{SES}_part-real_dwi.bval")
    delta = np.loadtxt(DWI / f"{SUB}_{SES}_dwi.delta")
    assert img.shape[:3] == tuple(shape), (img.shape, shape)
    idx = np.where(bval < 1)[0]              # the 50 b0 volumes carry Delta = 0 and serve both Delta
    assert np.all(delta[idx] == 0) and len(idx) == 50
    vols = np.stack([np.asanyarray(img.dataobj[..., int(i)])[mask_idx][rows] for i in idx], axis=1)
    v = float(np.median(vols.std(axis=1, ddof=1) / vols.mean(axis=1)))
    res = {19: v, 49: v}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{f"D{k}": v for k, v in res.items()})
    return res


# ----------------------------------------------------------------------------- posteriors

def amp_marg(Mw, Lw, blocks):
    """Free-amplitude residual Q (n_vox, n_lib), sum_b log(s_b.s_b), and 'all amplitudes > 0' mask."""
    Q = np.repeat((Mw ** 2).sum(1)[:, None], Lw.shape[0], axis=1)
    slr = np.zeros(Lw.shape[0])
    ok = np.ones(Q.shape, bool)
    for cols in blocks:
        MR = Mw[:, cols] @ Lw[:, cols].T
        rr = (Lw[:, cols] ** 2).sum(1)
        Q -= MR ** 2 / rr[None, :]
        slr += np.log(rr)
        ok &= MR > 0
    Q = np.maximum(Q, 1e-12 * (Mw ** 2).sum(1)[:, None])
    return Q, slr, ok


def summarize(logL, logprior, P, orders, truth=None):
    """Posterior moments, n_eff, 90% central-interval coverage, log evidence for one chunk."""
    lw = logprior[None, :] + logL
    logZ = logsumexp(lw, axis=1)
    W = np.exp(lw - logZ[:, None])
    mean = W @ P
    sd = np.sqrt(np.clip(W @ P ** 2 - mean ** 2, 0, None))
    out = dict(mean=mean, sd=sd, n_eff=1.0 / (W ** 2).sum(1), wmax=W.max(1), logZ=logZ)
    if truth is not None:
        cov = np.empty((W.shape[0], P.shape[1]), bool)
        for j, o in enumerate(orders):
            cw = np.cumsum(W[:, o], axis=1)
            x = P[o, j]
            lo = x[np.minimum((cw < 0.05).sum(1), len(o) - 1)]
            hi = x[np.minimum((cw < 0.95).sum(1), len(o) - 1)]
            cov[:, j] = (truth[:, j] >= lo - 1e-12) & (truth[:, j] <= hi + 1e-12)
        out["cover90"] = cov
    return out


def run_variants(norm, raw, s0d, cand, cand_b0, triples, ndir, sig_dir, truth=None, sub_vi=None):
    """All posteriors, chunked over voxels.  norm/raw: b>0 columns; s0d: (n_vox, 1) shared b0 mean."""
    L, q, P = cand["L"], cand["q"], cand["P"]
    Lb = cand_b0["L"]
    orders = [np.argsort(P[:, j]) for j in range(P.shape[1])]
    logq = np.log(q / q.sum())
    Ds = sorted({t[1] for t in triples})
    # B2 data: b>0 columns then the shared b0 column (cand_b0 was built in this order); one amplitude
    trip_b0 = triples + [(8.0, Ds[0], 0.0)]
    omega = np.array([ndir[(int(t[1]), t[2])] for t in trip_b0], float)
    blocks = [np.arange(len(trip_b0))]
    sig_raw_rel = np.array([sig_dir[int(D)] for D in Ds]).mean()
    N1, N2, m2 = raw.shape[1], len(trip_b0), len(blocks)
    res = {k: [] for k in ("M0", "M0free", "B1", "B2", "G2")}
    extra = {"sigma_hat_dir": [], "logZ_B2_vimax080": []}
    t_m0 = t_b2 = 0.0
    for s in range(0, raw.shape[0], CHUNK):
        sl = slice(s, s + CHUNK)
        tr = None if truth is None else truth[sl]
        t0 = time.perf_counter()
        sse = (norm[sl] ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None, :] - 2 * norm[sl] @ L.T
        res["M0"].append(summarize(-np.clip(sse, 0, None) / (2 * SIGMA_M ** 2), logq, P, orders, tr))
        t_m0 += time.perf_counter() - t0
        # MADI free S0 (formula of madi.fitters.bayes_fit, fit_s0=True; checked against it below)
        Q1, slr1, ok1 = amp_marg(raw[sl], L, [np.arange(N1)])
        S0c = (raw[sl] @ L.T) / (L ** 2).sum(1)[None, :]
        lf = np.where(ok1, -Q1 / (2 * SIGMA_M ** 2 * np.where(ok1, S0c, 1.0) ** 2), -np.inf)
        res["M0free"].append(summarize(lf, logq, P, orders, tr))
        res["B1"].append(summarize(np.where(ok1, -0.5 * slr1[None, :] - 0.5 * (N1 - 1) * np.log(Q1), -np.inf),
                                   logq, P, orders, tr))
        t0 = time.perf_counter()
        Mw = np.c_[raw[sl], s0d[sl]] * np.sqrt(omega)[None, :]
        Lw = Lb * np.sqrt(omega)[None, :]
        Q2, slr2, ok2 = amp_marg(Mw, Lw, blocks)
        lb2 = np.where(ok2, -0.5 * slr2[None, :] - 0.5 * (N2 - m2) * np.log(Q2), -np.inf)
        r = summarize(lb2, logq, P, orders, tr)
        t_b2 += time.perf_counter() - t0
        res["B2"].append(r)
        # implied per-direction relative noise of the best entry: sqrt(Q_min/(N-m)) / S0
        extra["sigma_hat_dir"].append(np.sqrt(Q2.min(1) / (N2 - m2)) / s0d[sl].mean(1))
        sig_raw = sig_raw_rel * s0d[sl].mean(1)
        res["G2"].append(summarize(np.where(ok2, -0.5 * slr2[None, :] - Q2 / (2 * sig_raw[:, None] ** 2), -np.inf),
                                   logq, P, orders, tr))
        if sub_vi is not None:   # evidence of the restricted prior v_i <= 0.80 (renormalised on its support)
            keep = sub_vi
            lq = np.log(q[keep] / q[keep].sum())
            extra["logZ_B2_vimax080"].append(logsumexp(lq[None, :] + lb2[:, keep], axis=1))
    cat = {k: {f: np.concatenate([c[f] for c in v]) for f in v[0]} for k, v in res.items()}
    ext = {k: np.concatenate(v) for k, v in extra.items() if v}
    return cat, ext, dict(t_M0_s=t_m0, t_B2_s=t_b2, n_vox=raw.shape[0], n_lib=L.shape[0])


def candidates(lib, meta, triples):
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    kios, rhos, Vs = (np.asarray(a, float) for a in (kios, rhos, Vs))
    P = np.c_[kios, np.log10(rhos), np.log10(Vs), rhos * Vs * 1e-6]
    return dict(L=np.asarray(L, float), q=np.asarray(q, float), P=P, raw=(kios, rhos, Vs))


NAMES = ("kio", "log10rho", "log10V", "vi")


def med(x):
    return float(np.median(x))


def table(cat, ref="M0"):
    rows = {}
    for k, r in cat.items():
        d = {"median_n_eff": med(r["n_eff"]), "frac_wmax_gt_0.5": float(np.mean(r["wmax"] > 0.5))}
        for j, n in enumerate(NAMES):
            d[f"median_sd_{n}"] = med(r["sd"][:, j])
            d[f"median_mean_{n}"] = med(r["mean"][:, j])
            d[f"median_abs_mean_diff_vs_{ref}_{n}"] = med(np.abs(r["mean"][:, j] - cat[ref]["mean"][:, j]))
        if "cover90" in r:
            for j, n in enumerate(NAMES):
                d[f"cover90_{n}"] = float(r["cover90"][:, j].mean())
        rows[k] = d
    return rows


# ----------------------------------------------------------------------------- main

def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    lib, meta = load_library(str(LIB)), load_library_meta(str(LIB))
    ndir = n_dir_table()
    reg = C.get_geom(SUB, SES, "real").region_idx()
    ras_all = np.concatenate([reg[r] for r in GM])
    ras = rng.choice(ras_all, N_VOX, replace=False)
    results = {"seed": SEED, "sigma_m": SIGMA_M, "n_dir": {f"{k[0]}_{k[1]:g}": v for k, v in ndir.items()}}

    for arm in ARMS:
        norm, raw, triples, mask_idx, shape, mask_path = load_arm(arm, meta["b_values"])
        assert all(t[2] > 0 for t in triples), triples
        rows = PE.native_rows(mask_path, mask_idx, shape, ras)
        assert (rows >= 0).all()
        sig_dir = b0_noise(mask_path, mask_idx, shape, rows)
        norm, raw = norm[rows], raw[rows]
        Ds = sorted({t[1] for t in triples})
        # shared b0 mean = raw / normalised (identical for every column; checked)
        s0all = raw / norm
        assert np.allclose(s0all, s0all[:, :1], rtol=1e-6)
        s0d = s0all[:, :1]
        cand = candidates(lib, meta, triples)
        cand_b0 = candidates(lib, meta, triples + [(8.0, Ds[0], 0.0)])
        vi_keep = cand["P"][:, 3] <= 0.80
        cat, ext, timing = run_variants(norm, raw, s0d, cand, cand_b0, triples, ndir, sig_dir, sub_vi=vi_keep)

        # check: the in-script M0free equals madi.fitters.bayes_fit(fit_s0=True) on 50 voxels
        bf = bayes_fit(norm[:50], lib, sigma_m=SIGMA_M, lib_delta_pairs=meta["delta_pairs"],
                       lib_b_values=meta["b_values"], n_b=meta["n_b"], fit_triples=triples, vi_min=0.40,
                       vi_max=0.99, fit_s0=True, raw_signal=raw[:50], use_gpu=False,
                       candidates=(cand["L"], *cand["raw"], cand["q"]))
        chk = float(np.max(np.abs(bf["kio_mean"] - cat["M0free"]["mean"][:50, 0])))

        # evidence: grid refinement (original vs 2x rho/V library) and the v_i <= 0.80 prior
        lib_o, meta_o = load_library(str(LIB_ORIG)), load_library_meta(str(LIB_ORIG))
        co = candidates(lib_o, meta_o, triples)
        co_b0 = candidates(lib_o, meta_o, triples + [(8.0, Ds[0], 0.0)])
        cat_o, _, _ = run_variants(norm, raw, s0d, co, co_b0, triples, ndir, sig_dir)
        lbf_grid = cat["B2"]["logZ"] - cat_o["B2"]["logZ"]
        lbf_vi = ext["logZ_B2_vimax080"] - cat["B2"]["logZ"]

        sh = ext["sigma_hat_dir"]
        results[arm] = dict(
            triples=triples, N_values_B2=len(triples) + 1, n_amplitudes_B2=1,
            b0_noise_sd_over_s0_per_volume=sig_dir,
            sigma_m_as_per_direction=[SIGMA_M * np.sqrt(ndir[(int(t[1]), t[2])]) for t in triples],
            sigma_hat_dir_B2_quantiles_5_25_50_75_95=np.quantile(sh, [.05, .25, .5, .75, .95]).tolist(),
            summary=table(cat),
            m0free_vs_bayes_fit_max_abs_kio_diff=chk,
            log_BF_rhoV2x_vs_original_lib_B2_quantiles_5_50_95=np.quantile(lbf_grid, [.05, .5, .95]).tolist(),
            log_BF_vimax080_vs_099_B2_quantiles_5_50_95=np.quantile(lbf_vi, [.05, .5, .95]).tolist(),
            corr_B2_logZ_vs_M0_neff=float(np.corrcoef(cat["B2"]["logZ"], np.log(cat["M0"]["n_eff"]))[0, 1]),
            timing=timing, whole_mask_voxels=int(len(mask_idx[0])),
        )

        # ---- synthetic: off-grid truths from the k_io-refined library, known noise
        lib_k, meta_k = load_library(str(LIB_K2X)), load_library_meta(str(LIB_K2X))
        ck = candidates(lib_k, meta_k, triples + [(8.0, Ds[0], 0.0)])
        on_grid = np.isin(np.round(ck["P"][:, 0], 6), np.round(np.unique(cand["P"][:, 0]), 6))
        pool = np.where(~on_grid & (ck["P"][:, 3] >= 0.5) & (ck["P"][:, 3] <= 0.9)
                        & (ck["P"][:, 0] >= 2) & (ck["P"][:, 0] <= 60))[0]
        pick = rng.choice(pool, N_SYN, replace=False)
        trip_b0 = triples + [(8.0, Ds[0], 0.0)]
        sd_val = np.array([sig_dir[int(t[1])] / np.sqrt(ndir[(int(t[1]), t[2])]) for t in trip_b0])
        clean = ck["L"][pick]                                  # S0 = 1
        noisy = clean + rng.standard_normal(clean.shape) * sd_val[None, :]
        nb = len(triples)
        s0_syn = noisy[:, nb:]
        raw_syn = noisy[:, :nb]
        norm_syn = raw_syn / s0_syn
        cs, _, _ = run_variants(norm_syn, raw_syn, s0_syn, cand, cand_b0, triples, ndir, sig_dir,
                                truth=ck["P"][pick])
        # M0 with sigma_m set to the true shell noise (mean over the b>0 values) for reference
        sig_true = float(np.sqrt(np.mean(sd_val[:nb] ** 2)))
        P = cand["P"]
        logq = np.log(cand["q"] / cand["q"].sum())
        orders = [np.argsort(P[:, j]) for j in range(P.shape[1])]
        parts = []
        for s in range(0, N_SYN, CHUNK):
            x = norm_syn[s:s + CHUNK]
            sse = (x ** 2).sum(1)[:, None] + (cand["L"] ** 2).sum(1)[None, :] - 2 * x @ cand["L"].T
            parts.append(summarize(-np.clip(sse, 0, None) / (2 * sig_true ** 2), logq, P, orders,
                                   ck["P"][pick][s:s + CHUNK]))
        cs["M0_truesigma"] = {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}
        results[arm]["synthetic"] = dict(n=N_SYN, true_shell_sd_rms=sig_true, summary=table(cs))
        print(f"{arm} done", flush=True)

    # ---- Monte Carlo SE of the source library at the two native (Delta, b) grid columns per Delta
    z = zipfile.ZipFile(LIB_UNIV)
    lu = np.load(LIB_UNIV)
    b_u, pd_, pD_ = lu["b_values"], lu["pair_deltas"], lu["pair_Deltas"]
    vis_u, fw_u = lu["vis"], lu["is_free_water"]
    info = z.getinfo("signal_variance.npy")
    assert info.compress_type == 0
    with open(LIB_UNIV, "rb") as fh:
        fh.seek(info.header_offset)
        hdr = fh.read(30)
        off = info.header_offset + 30 + int.from_bytes(hdr[26:28], "little") + int.from_bytes(hdr[28:30], "little")
        fh.seek(off)
        ver = np.lib.format.read_magic(fh)
        shp, fo, dt = np.lib.format._read_array_header(fh, ver)
        data_off = fh.tell()
    var = np.memmap(LIB_UNIV, dtype=dt, mode="r", offset=data_off, shape=shp, order="F" if fo else "C")
    keep = np.where(~fw_u & (vis_u >= 0.4) & (vis_u <= 0.99))[0]
    mc = {}
    for D in (19, 49):
        pi = int(np.where((pd_ == 8) & (pD_ == D))[0][0])
        for b in (1500.0, 6000.0):
            col = pi * len(b_u) + int(np.argmin(np.abs(b_u - b)))
            se = np.sqrt(np.asarray(var[keep, col], float) / 40.0)
            n = ndir.get((D, b))
            shell_sd = sig_dir_global(results) / np.sqrt(n) if n else None
            mc[f"D{D}_b{b:g}"] = dict(mc_se_quantiles_50_95_max=np.quantile(se, [.5, .95, 1.0]).tolist(),
                                      shell_noise_sd=shell_sd,
                                      ratio_median=None if shell_sd is None else float(np.median(se) / shell_sd))
    results["mc_se"] = mc
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(results, indent=1, default=float))


def sig_dir_global(results):
    v = results["A8_all"]["b0_noise_sd_over_s0_per_volume"]
    return float(np.mean(list(v.values())))


if __name__ == "__main__":
    main()
