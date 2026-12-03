"""Decisive simulation: does Springer's MADI II protocol + library matching turn our GM tissue into his GM values?

Truth sets (library entries; realised k_io, rho, V):
  ourGM / ourWM : one draw per voxel from the sub-001 A8 posterior of 2000 cortical-GM / cerebral-WM voxels
                  (outputs/ground_truth_A8_posterior_draws.csv, sample_ground_truth.py);
  sprGM / sprWM : 2000 draws (uniform, with replacement) from the library entries in the +-30% box around
                  Springer's Table 2 GM (rho 0.11e6, V 6.0, k_io 6.6) / WM (0.69e6, 0.91, 22) point (the same
                  boxes as springer_discrepancy Test A).
Protocols (libraries/springer_protocols.npz, build_springer_library.py): PGSE stand-ins for his twice-refocused
SE, 16 b in 0..5000: eff_d10/20/30 (Delta - delta/3 = 36), lit_d10/20/30 (Delta = 36), narrow_d1 (delta 1,
Delta 36; his narrow-pulse constant-t_D library model).  Control: cdmd_A8 (our 9 A8 columns, production library).

Noise:
  Springer protocols: magnitude data.  Per direction, complex Gaussian noise sd 1/SNR0 on S0 = 1; three
    orthogonal directions per b > 0 combined as the geometric mean of the magnitudes (Siemens TRACEW; the library
    is orientation-averaged, so each direction has the same mean signal); one b = 0 magnitude image; data are
    S(b)/S(0) with the measured b = 0 (his "S(b)/S0" decays).  SNR0 = per-image b = 0 SNR: inf, 48, 24, 12
    (primary), 6.  --trace arith switches to the arithmetic mean (sensitivity).
  cdmd_A8: part-real data, Gaussian; per-shell sd = 0.0474 / sqrt(n_directions) (the madi-prep b0 temporal-noise
    estimate), S0 from 50 b0 volumes taken as exact; also noiseless.
Matchers, on the b > 0 points (b = 0 is identically 1 after normalisation):
  MAP   : nearest library entry, argmin ||m - s_i||^2 (his noniterative least-squares matching);
  Bayes : posterior mean with the library quadrature prior, w_i ∝ q_i exp(-SSE_i / 2 sigma^2).  sigma for the
          Springer protocols = rms(m - s_true) at that (protocol, SNR0), pooled over ourGM+ourWM (an oracle
          'sigopt'); for noiseless data the SNR0 = 12 value; for cdmd_A8 the production sigma_m 0.010934.
  each with candidate windows v_i 0.40-0.99 (ours) and 0.50-0.95 (his library floor + his v_i <= 0.95 limit).
Fit library = generating library ('self'), and also narrow_d1 for data generated with any finite-delta pair
('narrow': a long-delta acquisition matched against a narrow-pulse library, the forward-model mismatch).

Outputs: outputs/sim_summary.csv (one row per scenario x matcher), outputs/sim_voxels.csv.gz (per voxel),
outputs/degeneracy.csv (noiseless signal distance from our GM/WM truth to Springer's boxes per protocol),
outputs/sigma_fit.csv.

    python analysis/cdmd_cohort/springer_protocol_sim/simulate_and_fit.py [--trace arith --tag arith]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LIB = HERE / "libraries/springer_protocols.npz"
GT = HERE / "outputs/ground_truth_A8_posterior_draws.csv"
PREP = REPO / "data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi"
OUT = HERE / "outputs"
N_TRUTH = 2000
SNRS = [np.inf, 48.0, 24.0, 12.0, 6.0]
SNR_PRIMARY = 12.0
SIGMA_M_CDMD = 0.010934
B0_SIGMA_PER_DIR = 0.0474           # madi-prep b0_noise.sigma_b0_over_S0_median (temporal SD / mean, 50 b0)
POINTS = {"sprGM": dict(rho=0.11e6, V=6.0, kio=6.6), "sprWM": dict(rho=0.69e6, V=0.91, kio=22.0)}
BOX_TOL = 0.30
VI_WINDOWS = {"vi040_099": (0.40, 0.99), "vi050_095": (0.50, 0.95)}
CHUNK = 500


def box_mask(kios, rhos, Vs, p, tol=BOX_TOL):
    return ((np.abs(rhos / p["rho"] - 1) <= tol) & (np.abs(Vs / p["V"] - 1) <= tol)
            & (np.abs(kios / p["kio"] - 1) <= tol))


def regime_gm(rhos, Vs):
    """Springer's GM regime, loosely: few large cells (his GM medians 0.11e6 / 6.0 pL)."""
    return (rhos <= 0.25e6) & (Vs >= 3.0)


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def springer_noise(s, snr, rng, trace):
    """s (n, 16) noiseless S/S0 with s[:, 0] = 1 -> noisy S(b)/S(0) for b > 0, shape (n, 15)."""
    if not np.isfinite(snr):
        return s[:, 1:].copy()
    sd = 1.0 / snr
    n = s.shape[0]
    b0 = np.abs(1.0 + sd * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))
    sb = s[:, 1:]
    mags = np.abs(sb[None] + sd * (rng.standard_normal((3,) + sb.shape) + 1j * rng.standard_normal((3,) + sb.shape)))
    tr = np.exp(np.log(mags).mean(0)) if trace == "geo" else mags.mean(0)
    return tr / b0[:, None]


def fit(m, L, logq, sigma, kios, rhos, Vs, boxes):
    """MAP index and Bayes posterior summaries for data m (n, f) against candidates L (c, f)."""
    res = {k: [] for k in ("imap", "best_sse", "post_kio", "post_rho", "post_V", "n_eff")}
    for k in boxes:
        res[f"mass_{k}"] = []
    l2 = np.sum(L * L, 1)[None, :]
    for i in range(0, len(m), CHUNK):
        mc = m[i:i + CHUNK]
        sse = np.maximum(np.sum(mc * mc, 1)[:, None] + l2 - 2.0 * mc @ L.T, 0.0)
        im = np.argmin(sse, 1)
        logw = logq[None, :] - sse / (2.0 * sigma ** 2)
        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw)
        w /= w.sum(1, keepdims=True)
        res["imap"].append(im)
        res["best_sse"].append(sse[np.arange(len(mc)), im])
        res["post_kio"].append(w @ kios)
        res["post_rho"].append(w @ rhos)
        res["post_V"].append(w @ Vs)
        res["n_eff"].append(1.0 / np.sum(w * w, 1))
        for k, bm in boxes.items():
            res[f"mass_{k}"].append(w[:, bm].sum(1))
    return {k: np.concatenate(v) for k, v in res.items()}


def q3(x):
    return np.percentile(x, [25, 50, 75])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", choices=["geo", "arith"], default="geo")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only-primary", action="store_true",
                    help="only SNR0 = 12 and inf, eff_d30 (for the --trace sensitivity run)")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    outs = [OUT / f"sim_summary{sfx}.csv", OUT / f"sim_voxels{sfx}.csv.gz"]
    for o in outs:
        if o.exists():
            raise SystemExit(f"refusing to overwrite {o}")
    t0 = time.time()
    lib = np.load(LIB)
    S, names = lib["S"], [str(x) for x in lib["pair_names"]]
    kios_all, rhos_all, Vs_all, vis = (lib[k].astype(float) for k in ("kios", "rhos", "Vs", "vis"))
    fw = lib["is_free_water"].astype(bool)
    q_all = lib["weights"].astype(float)
    base = (vis >= 0.40) & (vis <= 0.99) & ~fw
    cand = np.flatnonzero(base)                                 # entry indices of all candidates
    kios, rhos, Vs = kios_all[cand], rhos_all[cand], Vs_all[cand]
    assert np.all(q_all[cand] > 0)
    win_masks = {w: (vis[cand] >= lo) & (vis[cand] <= hi) for w, (lo, hi) in VI_WINDOWS.items()}
    boxes = {k: box_mask(kios, rhos, Vs, p) for k, p in POINTS.items()}
    print(f"[sim] {len(cand)} candidates; box entries " + ", ".join(f"{k} {v.sum()}" for k, v in boxes.items()),
          flush=True)

    # ---- truth sets (entry indices)
    gt = pd.read_csv(GT)
    rng0 = np.random.default_rng(seed_of("truth"))
    truths = {"ourGM": gt.loc[gt.region == "cortical_GM", "entry_draw"].to_numpy()[:N_TRUTH],
              "ourWM": gt.loc[gt.region == "cerebral_WM", "entry_draw"].to_numpy()[:N_TRUTH]}
    for k in POINTS:
        truths[k] = rng0.choice(cand[boxes[k]], size=N_TRUTH, replace=True)

    # ---- CDMD per-shell noise from the madi-prep JSONs
    ndir = {}
    for D in (19, 49):
        js = json.loads((PREP / f"sub-001_ses-01_part-real_acq-delta{D}_desc-shellavg_dwi.json").read_text())
        for sh in js["shells_kept"]:
            ndir[(float(D), float(sh["b_s_mm2"]))] = sh["n_directions_averaged"]
    cd_trip = lib["cdmd_A8_triples"]
    cd_sd = np.array([B0_SIGMA_PER_DIR / np.sqrt(ndir[(D, b)]) for _, D, b in cd_trip])
    S_cd = lib["S_cdmd_A8"]

    # ---- protocols: (gen_name, gen_matrix (entries, f) or None, list of fit names)
    gen_pairs = names if not args.only_primary else ["eff_d30"]
    snrs = SNRS if not args.only_primary else [np.inf, SNR_PRIMARY]

    def lib_feat(name):
        return S[names.index(name)][:, 1:] if name != "cdmd_A8" else S_cd

    # sigma_fit per (gen pair, SNR): rms(m - s_true) pooled over ourGM + ourWM
    sig_rows, sigma_fit = [], {}
    for gname in gen_pairs:
        for snr in snrs:
            if not np.isfinite(snr):
                continue
            rng = np.random.default_rng(seed_of("sigma", gname, snr, args.trace))
            ents = np.concatenate([truths["ourGM"], truths["ourWM"]])
            s = S[names.index(gname)][ents]
            m = springer_noise(s, snr, rng, args.trace)
            r = m - s[:, 1:]
            sigma_fit[(gname, snr)] = float(np.sqrt(np.mean(r ** 2)))
            sig_rows.append(dict(protocol=gname, snr0=snr, trace=args.trace, sigma_fit=sigma_fit[(gname, snr)],
                                 rms_per_b=json.dumps(np.sqrt(np.mean(r ** 2, 0)).round(4).tolist()),
                                 mean_bias_per_b=json.dumps(np.mean(r, 0).round(4).tolist()),
                                 sd_per_dir_over_sqrt3=1.0 / snr / np.sqrt(3)))
    for gname in gen_pairs:
        sigma_fit[(gname, np.inf)] = sigma_fit[(gname, SNR_PRIMARY)]

    summ, vox = [], []
    scen = []
    for tname in truths:
        for gname in gen_pairs:
            fits = ["self"] + (["narrow_d1"] if gname != "narrow_d1" else [])
            for snr in snrs:
                scen.append((tname, gname, snr, fits))
        if not args.only_primary:
            for sd_name in ("none", "thermal", "sigma_m"):
                scen.append((tname, "cdmd_A8", sd_name, ["self"]))

    for tname, gname, noise, fits in scen:
        ents = truths[tname]
        rng = np.random.default_rng(seed_of("data", tname, gname, noise, args.trace))
        if gname == "cdmd_A8":
            s = S_cd[ents]
            sd = {"none": 0.0, "thermal": cd_sd, "sigma_m": np.full(len(cd_sd), SIGMA_M_CDMD)}[noise]
            m = s + rng.standard_normal(s.shape) * sd
            sig = SIGMA_M_CDMD
        else:
            m = springer_noise(S[names.index(gname)][ents], noise, rng, args.trace)
            sig = sigma_fit[(gname, noise)]
        for fname in fits:
            fit_lib = gname if fname == "self" else fname
            Lall = lib_feat(fit_lib)[cand]
            for wname, wm in win_masks.items():
                L = Lall[wm]
                kk, rr, VV = kios[wm], rhos[wm], Vs[wm]
                bx = {k: v[wm] for k, v in boxes.items()}
                r = fit(m, L, np.log(q_all[cand][wm]), sig, kk, rr, VV, bx)
                im = r["imap"]
                row = dict(truth=tname, gen=gname, fit_lib=fit_lib, noise=noise, trace=args.trace,
                           vi_window=wname, sigma_fit=sig, n=len(ents),
                           truth_vi_in_window=float(np.mean((vis[ents] >= VI_WINDOWS[wname][0])
                                                            & (vis[ents] <= VI_WINDOWS[wname][1]))),
                           med_best_chi2=float(np.median(r["best_sse"]) / sig ** 2),
                           med_n_eff=float(np.median(r["n_eff"])))
                for p, tv, mv, pv in (("kio", kios_all[ents], kk[im], r["post_kio"]),
                                      ("rho", rhos_all[ents] / 1e6, rr[im] / 1e6, r["post_rho"] / 1e6),
                                      ("V", Vs_all[ents], VV[im], r["post_V"])):
                    row[f"truth_med_{p}"] = float(np.median(tv))
                    row[f"map_p25_{p}"], row[f"map_med_{p}"], row[f"map_p75_{p}"] = q3(mv)
                    row[f"bayes_p25_{p}"], row[f"bayes_med_{p}"], row[f"bayes_p75_{p}"] = q3(pv)
                row["map_exact_frac"] = float(np.mean(cand[wm][im] == ents))
                for k in POINTS:
                    row[f"map_frac_in_{k}_box"] = float(np.mean(bx[k][im]))
                    row[f"bayes_mean_mass_{k}_box"] = float(np.mean(r[f"mass_{k}"]))
                    row[f"bayes_frac_mass_gt05_{k}_box"] = float(np.mean(r[f"mass_{k}"] > 0.5))
                row["map_frac_gm_regime"] = float(np.mean(regime_gm(rr[im], VV[im])))
                row["bayes_frac_gm_regime"] = float(np.mean(regime_gm(r["post_rho"], r["post_V"])))
                summ.append(row)
                vox.append(pd.DataFrame(dict(
                    truth=tname, gen=gname, fit_lib=fit_lib, noise=str(noise), vi_window=wname,
                    entry_true=ents, kio_true=kios_all[ents], rho_true=rhos_all[ents], V_true=Vs_all[ents],
                    entry_map=cand[wm][im], kio_map=kk[im], rho_map=rr[im], V_map=VV[im],
                    kio_bayes=r["post_kio"], rho_bayes=r["post_rho"], V_bayes=r["post_V"],
                    n_eff=r["n_eff"], chi2_best=r["best_sse"] / sig ** 2,
                    mass_sprGM=r["mass_sprGM"], mass_sprWM=r["mass_sprWM"])))
        print(f"[sim] {tname:5s} {gname:9s} noise {str(noise):8s} done ({time.time() - t0:.0f}s): "
              + " | ".join(f"{x['fit_lib']}/{x['vi_window'][2:5]} MAP {x['map_med_kio']:.1f}/{x['map_med_rho']:.3f}"
                           f"/{x['map_med_V']:.2f} B {x['bayes_med_kio']:.1f}/{x['bayes_med_rho']:.3f}/"
                           f"{x['bayes_med_V']:.2f} inGM {x['map_frac_in_sprGM_box']:.2f}"
                           for x in summ[-len(fits) * len(win_masks):]), flush=True)

    pd.DataFrame(summ).to_csv(outs[0], index=False)
    pd.concat(vox).to_csv(outs[1], index=False)
    pd.DataFrame(sig_rows).to_csv(OUT / f"sigma_fit{sfx}.csv", index=False)

    # ---- degeneracy: noiseless distance from truth-set entries to each Springer box, per protocol
    if not args.only_primary:
        deg = []
        for pname in names + ["cdmd_A8"]:
            F = lib_feat(pname)
            for tname in ("ourGM", "ourWM"):
                ents = np.unique(truths[tname])
                cnt = np.bincount(np.searchsorted(ents, truths[tname]), minlength=len(ents))
                for k in POINTS:
                    Bx = F[cand[boxes[k]]]
                    d2 = (np.sum(F[ents] ** 2, 1)[:, None] + np.sum(Bx ** 2, 1)[None, :] - 2 * F[ents] @ Bx.T).min(1)
                    d2 = np.repeat(np.maximum(d2, 0), cnt)
                    sig = SIGMA_M_CDMD if pname == "cdmd_A8" else sigma_fit.get((pname, SNR_PRIMARY), np.nan)
                    deg.append(dict(protocol=pname, truth=tname, box=k, sigma=sig,
                                    med_rms_dist=float(np.median(np.sqrt(d2 / F.shape[1]))),
                                    med_dchi2=float(np.median(d2) / sig ** 2),
                                    frac_dchi2_lt4=float(np.mean(d2 / sig ** 2 < 4))))
        pd.DataFrame(deg).to_csv(OUT / "degeneracy.csv", index=False)
    print(f"[sim] wrote {', '.join(o.name for o in outs)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
