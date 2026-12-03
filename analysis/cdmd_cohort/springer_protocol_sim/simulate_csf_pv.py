"""CSF partial-volume arm: our GM tissue plus a free-water signal fraction, matched by Springer's protocol + library.

MADI II (p. 8) notes that voxels containing acellular water lower rho but, because his library has no entries with
v_i < 0.5, "this seems to cause artifactual V increases".  His DWI voxels were 1.6 x 1.6 x 3.2 mm (8.2 uL) with
TE 92 ms, so cortical-GM voxels can carry sulcal CSF, and CSF's long T2 inflates its signal share (roughly: a 10%
CSF volume is a ~25% signal fraction at TE 92 for T2 90 vs 2000 ms and PD 0.8 vs 1).

Truth: the ourGM posterior draws (simulate_and_fit.py) mixed as s = (1 - f) s_tissue + f s_fw, f = signal
fraction of the library's free-water atom (D0 = 3 um^2/ms) under the same protocol.  Protocols eff_d30 (generate)
fitted with eff_d30 and narrow_d1; SNR0 inf, 48, 24, 12, geometric-mean trace; MAP and Bayes exactly as in
simulate_and_fit.py (no free-water candidate: his library had none), both v_i windows.

    python analysis/cdmd_cohort/springer_protocol_sim/simulate_csf_pv.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import simulate_and_fit as SF

FRACS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
GEN = "eff_d30"
FITS = ["eff_d30", "narrow_d1"]
SNRS = [np.inf, 48.0, 24.0, 12.0]
OUT = SF.OUT / "csf_pv_summary.csv"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    t0 = time.time()
    lib = np.load(SF.LIB)
    S, names = lib["S"], [str(x) for x in lib["pair_names"]]
    kios_all, rhos_all, Vs_all, vis = (lib[k].astype(float) for k in ("kios", "rhos", "Vs", "vis"))
    fw = lib["is_free_water"].astype(bool)
    assert fw.sum() == 1
    q_all = lib["weights"].astype(float)
    cand = np.flatnonzero((vis >= 0.40) & (vis <= 0.99) & ~fw)
    kios, rhos, Vs = kios_all[cand], rhos_all[cand], Vs_all[cand]
    boxes = {k: SF.box_mask(kios, rhos, Vs, p) for k, p in SF.POINTS.items()}
    sig_tab = pd.read_csv(SF.OUT / "sigma_fit.csv")
    sigma = float(sig_tab.loc[(sig_tab.protocol == GEN) & (sig_tab.snr0 == SF.SNR_PRIMARY)
                              & (sig_tab.trace == "geo"), "sigma_fit"].iloc[0])
    gt = pd.read_csv(SF.GT)
    ents = gt.loc[gt.region == "cortical_GM", "entry_draw"].to_numpy()[:SF.N_TRUTH]
    s_t = S[names.index(GEN)][ents]
    s_fw = S[names.index(GEN)][np.flatnonzero(fw)[0]]
    b = lib["target_b"]
    print(f"[csf] free-water atom under {GEN}: S(b=1000) {s_fw[3]:.3f} (exp(-3) = {np.exp(-3):.3f}), "
          f"S(5000) {s_fw[-1]:.2e}; sigma_fit {sigma:.4f}", flush=True)
    rows = []
    for f in FRACS:
        s = (1 - f) * s_t + f * s_fw[None, :]
        for snr in SNRS:
            rng = np.random.default_rng(SF.seed_of("csf", f, snr))
            m = SF.springer_noise(s, snr, rng, "geo")
            for fit_lib in FITS:
                Lall = S[names.index(fit_lib)][:, 1:][cand]
                for wname, (lo, hi) in SF.VI_WINDOWS.items():
                    wm = (vis[cand] >= lo) & (vis[cand] <= hi)
                    r = SF.fit(m, Lall[wm], np.log(q_all[cand][wm]), sigma, kios[wm], rhos[wm], Vs[wm],
                               {k: v[wm] for k, v in boxes.items()})
                    im = r["imap"]
                    row = dict(csf_signal_frac=f, snr0=snr, gen=GEN, fit_lib=fit_lib, vi_window=wname,
                               sigma_fit=sigma, med_best_chi2=float(np.median(r["best_sse"]) / sigma ** 2))
                    for p, mv, pv, sc in (("kio", kios[wm][im], r["post_kio"], 1), ("rho", rhos[wm][im], r["post_rho"], 1e6),
                                          ("V", Vs[wm][im], r["post_V"], 1)):
                        row[f"map_p25_{p}"], row[f"map_med_{p}"], row[f"map_p75_{p}"] = SF.q3(mv / sc)
                        row[f"bayes_med_{p}"] = float(np.median(pv / sc))
                    row["map_med_vi"] = float(np.median(vis[cand][wm][im]))
                    row["map_frac_in_sprGM_box"] = float(np.mean(boxes["sprGM"][wm][im]))
                    row["map_frac_gm_regime"] = float(np.mean(SF.regime_gm(rhos[wm][im], Vs[wm][im])))
                    row["bayes_mean_mass_sprGM_box"] = float(np.mean(r["mass_sprGM"]))
                    rows.append(row)
                    print(f"[csf] f {f:.2f} SNR0 {snr:>4} {fit_lib:9s} {wname}: MAP {row['map_med_kio']:.1f} / "
                          f"{row['map_med_rho']:.3f} / {row['map_med_V']:.2f} (v_i {row['map_med_vi']:.2f}), "
                          f"Bayes {row['bayes_med_kio']:.1f} / {row['bayes_med_rho']:.3f} / {row['bayes_med_V']:.2f}, "
                          f"in GM box {row['map_frac_in_sprGM_box']:.3f}, regime {row['map_frac_gm_regime']:.3f}",
                          flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"[csf] wrote {OUT} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
