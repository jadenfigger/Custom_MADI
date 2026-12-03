"""Ground truth for the Springer-protocol simulation: library entries drawn from the sub-001 A8 posterior.

For N_VOX random voxels each of cortical GM and cerebral WM (sub-001 ses-01 part-real, the cohort region masks),
this reproduces the A8_all_bayes_sigopt posterior exactly as springer_discrepancy/test_a_likelihood.py does
(fit_data.load_dwi_and_average + madi.fitters.prepare_bayes_candidates, fixed S0, sigma_m 0.010934,
w_i ∝ q_i exp(-SSE_i / 2 sigma_m^2)) and draws one library entry per voxel from w.  Those entries are
"the tissue our multi-Delta data say is there", including its posterior spread.  Also stored: each voxel's MAP
entry and posterior mean, and its measured A8 S/S0 (for checks).

Validation: posterior means of the sampled voxels against A8_all_bayes_sigopt/{kio,rho,V}_mean.nii.gz.

    python analysis/cdmd_cohort/springer_protocol_sim/sample_ground_truth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/springer_discrepancy"))
import test_a_likelihood as TA  # noqa: E402  (its sys.path setup also exposes fit_data, common, madi)
from madi.library import load_library, load_library_meta  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402

C = TA.C
N_VOX = 2000
SEED = 20261017
REGIONS = ["cortical_GM", "cerebral_WM"]
OUT = HERE / "outputs/ground_truth_A8_posterior_draws.csv"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    rng = np.random.default_rng(SEED)
    lib = load_library(str(TA.LIB))
    meta = load_library_meta(str(TA.LIB))
    raw = np.load(TA.LIB)
    vis, fw = raw["vis"].astype(float), raw["is_free_water"].astype(bool)
    entry_idx = np.flatnonzero((vis >= 0.40) & (vis <= 0.99) & ~fw)

    measured, fit_triples, mask_idx, shape, mask_path = TA.load_arm("A8_all", meta["b_values"])
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    assert len(kios) == len(entry_idx)
    assert np.array_equal(kios, raw["kios"][entry_idx]) and np.array_equal(rhos, raw["rhos"][entry_idx]) \
        and np.array_equal(Vs, raw["Vs"][entry_idx]), "candidate order != library order"

    geom = C.get_geom(TA.SUB, TA.SES, TA.PART)
    reg_idx = geom.region_idx()
    row_map = TA.native_rows_for_ras(mask_path, mask_idx, shape)
    refs = {p: C.load_ras(TA.FITS / "A8_all_bayes_sigopt" / f"{p}_mean.nii.gz", dtype=np.float64)[0].ravel()
            for p in ("kio", "rho", "V")}
    logq = np.log(q)
    frames = []
    for reg in REGIONS:
        ras = rng.choice(reg_idx[reg], size=N_VOX, replace=False)
        rows = row_map[ras]
        assert (rows >= 0).all()
        m = measured[rows]
        sse = np.maximum(np.sum(m * m, 1)[:, None] + np.sum(L * L, 1)[None, :] - 2 * m @ L.T, 0.0)
        logw = logq[None, :] - sse / (2 * TA.SIGMA_M ** 2)
        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw)
        w /= w.sum(1, keepdims=True)
        cdf = np.cumsum(w, 1)
        draw = np.minimum((cdf < rng.random(N_VOX)[:, None]).sum(1), w.shape[1] - 1)
        imap = np.argmin(sse, 1)
        df = pd.DataFrame(dict(region=reg, ras_flat=ras, cand_draw=draw, entry_draw=entry_idx[draw],
                               kio=kios[draw], rho=rhos[draw], V=Vs[draw], vi=vis[entry_idx[draw]],
                               entry_map=entry_idx[imap], kio_map=kios[imap], rho_map=rhos[imap], V_map=Vs[imap],
                               post_kio=w @ kios, post_rho=w @ rhos, post_V=w @ Vs,
                               n_eff=1.0 / np.sum(w ** 2, 1), best_chi2=sse[np.arange(N_VOX), imap] / TA.SIGMA_M ** 2))
        for j, (d, D, b) in enumerate(fit_triples):
            df[f"meas_D{int(D)}_b{int(b)}"] = m[:, j]
        for p in ("kio", "rho", "V"):
            rel = np.abs(df[f"post_{p}"].to_numpy() / refs[p][ras] - 1)
            print(f"[gt] {reg} validation post_{p} vs A8_all_bayes_sigopt: max rel diff {rel.max():.2e}", flush=True)
            assert rel.max() < 1e-5
        print(f"[gt] {reg}: draws median kio {df.kio.median():.1f}, rho {df.rho.median() / 1e6:.3f}e6, "
              f"V {df.V.median():.3f}, vi {df.vi.median():.3f}; posterior-mean medians "
              f"{df.post_kio.median():.1f} / {df.post_rho.median() / 1e6:.3f} / {df.post_V.median():.3f}; "
              f"unique entries drawn {df.entry_draw.nunique()}", flush=True)
        frames.append(df)
    OUT.parent.mkdir(exist_ok=True)
    pd.concat(frames).to_csv(OUT, index=False)
    print(f"[gt] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
