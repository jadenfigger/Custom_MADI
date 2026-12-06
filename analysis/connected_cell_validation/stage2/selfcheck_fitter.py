"""G12 fitter self-check on the real banks (DESIGN §3). Local, cheap (seconds). Writes local_cache/g12_selfcheck.json.

(a) Identity: noise-free signals of 200 bank members -> minimum-loss member is the member itself (chi2 = 0):
    proves shell/pair/b indexing of the fitter against the bank.
(b) Posterior calibration: 400 members drawn from the bank prior q, plus sigma_shell Gaussian noise
    (seed 20261206). Bayesian coverage of the 68% / 95% ln V credible intervals must be nominal
    (pass: 68% in [0.62, 0.74], 95% in [0.92, 0.98]; binomial 3-SE bands for n = 400).
(c) Noise-free bias of the posterior median: median |ln V_med - ln V_true| over interior members (informational).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitlib as F  # noqa: E402


def run(protocol, n_id=200, n_cal=400, seed=20261206):
    t0 = time.time()
    bank = F.load_bank(protocol)
    shells = F.protocol_shells(protocol)
    rng = np.random.default_rng(seed)
    L = bank.signals(shells)
    sig = F.shell_sigma()
    lnV = np.log(bank.V)
    interior = (bank.V > bank.V.min() * F.EDGE_FACTOR) & (bank.V < bank.V.max() / F.EDGE_FACTOR) & \
               (bank.kio < bank.kio.max())
    # (a)
    ids = rng.choice(np.flatnonzero(interior), n_id, replace=False)
    fa = F.fit(L[ids], bank, shells)
    ident = np.array([bank.V[d["imin"]] == bank.V[i] and bank.rho[d["imin"]] == bank.rho[i]
                      and bank.kio[d["imin"]] == bank.kio[i] for d, i in zip(fa, ids)])
    chi0 = np.array([d["chi2_min"] for d in fa])
    med_err = np.median(np.abs(np.array([d["lnV_med"] for d in fa]) - lnV[ids]))
    # (b)
    cal = rng.choice(bank.N, n_cal, replace=True, p=bank.q)
    m = L[cal] + rng.normal(size=(n_cal, len(shells))) * sig
    fb = F.fit(m, bank, shells)
    c68 = np.mean([(d["lnV_q16"] <= lnV[i] <= d["lnV_q84"]) for d, i in zip(fb, cal)])
    c95 = np.mean([(d["lnV_q025"] <= lnV[i] <= d["lnV_q975"]) for d, i in zip(fb, cal)])
    res = dict(protocol=protocol, bank=str(bank.path.relative_to(F.REPO)), bank_sha256=F.sha256_file(bank.path),
               N=bank.N, shells=[s[:3] for s in shells], sigma_shell=sig.tolist(),
               identity_fraction=float(ident.mean()), chi2_identity_max=float(chi0.max()),
               noise_free_median_abs_lnV_err=float(med_err),
               coverage68=float(c68), coverage95=float(c95), n_cal=n_cal,
               pass_identity=bool(ident.mean() == 1.0 or chi0.max() < 1e-12),
               pass_calibration=bool(0.62 <= c68 <= 0.74 and 0.92 <= c95 <= 0.98),
               seconds=time.time() - t0)
    return res


if __name__ == "__main__":
    out = [run(p) for p in ("CDMD", "C2")]
    for r in out:
        print(json.dumps({k: v for k, v in r.items() if k not in ("shells", "sigma_shell")}))
    dst = F.STUDY / "local_cache" / "g12_selfcheck.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    sys.exit(0 if all(r["pass_identity"] and r["pass_calibration"] for r in out) else 1)
