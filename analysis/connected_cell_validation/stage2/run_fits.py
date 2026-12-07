"""Stage 2 fits of the production signals (lead-owned; DESIGN §4). Local CPU only, read-only on banks.

    python stage2/run_fits.py [--merged PATH] [--out stage2/out/fits] [--only RUN_ID,...]

For every voxel, convergence and lattice run of the verified production merge, builds the nine-shell signals
of each protocol and fits them with `fitlib.fit`:
  rows = [point (mean of 16 batches), 16 delete-one-batch jackknife, (optionally) 200 scanner-noise draws]
Scanner-noise draws: N(0, sigma_shell), seed 20261206, the SAME 200 x 9 draws for every run and protocol
(common random numbers, so paired contrasts can be formed per draw).

Conditions (labels are used by stage2/endpoints.py):
  primary   v_i 0.80, D_e = D_i, S0 = 1, bank prior, alpha = D_i/3           banks CDMD, C2, UNIV x4 protocols
  amp       S0 free in [0.9, 1.1]                                             CDMD, C2   (+noise)
  flat      flat prior in (log rho, log V, k)                                 CDMD, C2   (+noise)
  vi65/vi90 v_i sensitivity                                                   CDMD, C2
  De1/De2/De3 D_e sensitivity (the one equal to D_i is the primary)           CDMD, C2
  density   fixed cell density: v_i = 0.80 V_cell / V(thick l40), only if 0.40 <= v_i <= 0.99
  arith     arithmetic direction means (32-dir even subset on 32-dir shells, 64 on 64-dir shells)
  alpha1    D_i = 2 runs fitted with the unscaled bank (misspecified D)
Lattice runs (explicit ECS): the simulated signal is the voxel signal; primary (+noise) and amp.
Each (run, bank, protocol, condition) writes one npz with the per-row fit fields; the point row also stores
the ln V profile. Atomic writes; an existing output is skipped (restartable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(HERE))
import fitlib  # noqa: E402
from ccv import units as U  # noqa: E402

MERGED = STUDY / "sol_returns/unpacked/out/ccv_v1_merged.npz"
OUT = HERE / "out" / "fits"
NOISE_SEED = 20261206
N_NOISE = 200
V_ANCHOR_UM3 = 1672.11636438658
B0 = U.b_col(0.0)
EVEN32 = np.arange(0, 64, 2)


def load_run(z, rid):
    meta = json.loads(str(z[f"{rid}__meta_json"][()]))
    d = {"meta": meta, "run": meta["run"], "S": z[f"{rid}__S_powder"].astype(float)}
    cos = z[f"{rid}__S_dir_cos"].astype(float)       # (nb, 8, 32, 64)
    d["S_a64"] = cos.mean(-1)
    d["S_a32"] = cos[..., EVEN32].mean(-1)
    return d


def arith_signal(d):
    """Acquisition-matched arithmetic means: 32-direction subset where the acquired shell had 32 directions."""
    S = d["S_a64"].copy()
    for proto in U.PROTOCOLS:
        for k, (dd, DD, b, p, bc) in enumerate(fitlib.protocol_shells(proto)):
            if U.N_DIR_9[k] == 32:
                S[:, p, bc] = d["S_a32"][:, p, bc]
    return S


def nine(S, proto):
    """S (..., 8, 32) -> (..., 9) nine-shell signal normalised to b = 0."""
    sh = fitlib.protocol_shells(proto)
    cols = [S[..., p, bc] / S[..., p, B0] for (_, _, _, p, bc) in sh]
    return np.stack(cols, -1)


def rows_from_batches(Sb):
    """Sb (nb, ...) -> (1 + nb, ...): point (mean) then delete-one-batch means."""
    nb = Sb.shape[0]
    tot = Sb.sum(0)
    jk = (tot[None] - Sb) / (nb - 1)
    return np.concatenate([Sb.mean(0)[None], jk], 0)


FIELDS = ["lnV_q025", "lnV_q16", "lnV_med", "lnV_q84", "lnV_q975", "V_app", "k_q025", "k_med", "k_q975",
          "k_mass0", "k_mass_max", "edge_mass", "chi2_min", "imin", "amp_min", "V_min", "k_min", "vi_min",
          "dchi2_k0", "acceptable", "n_eff", "lnV_mean", "lnV_sd", "k_mean"]


def do_fit(path, m, bank, proto, alpha, amp, prior, meta):
    if path.exists():
        return "skip"
    shells = fitlib.protocol_shells(proto)
    res = fitlib.fit(m, bank, shells, alpha=alpha, amp=amp, prior=prior)
    prof = fitlib.fit(m[:1], bank, shells, alpha=alpha, amp=amp, prior=prior, want_profile=True)[0]
    arr = {f: np.array([r[f] for r in res]) for f in FIELDS}
    arr["profile_lnV"] = prof["profile_lnV"]
    arr["profile_chi2"] = prof["profile_chi2"]
    arr["signal"] = m
    arr["meta_json"] = np.array(json.dumps(meta))
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arr)
    tmp.replace(path)
    return "ok"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=str(MERGED))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.merged, allow_pickle=False)
    man = json.loads(str(z["manifest_json"][()]))
    runs = [r for r in man["runs"] if r["kind"] in ("voxel", "convergence", "lattice")]
    if a.only:
        keep = set(a.only.split(","))
        runs = [r for r in runs if r["run_id"] in keep]
    sig = fitlib.shell_sigma()
    noise = np.random.default_rng(NOISE_SEED).normal(size=(N_NOISE, 9)) * sig
    np.save(out / "noise_draws.npy", noise)
    t0 = time.time()
    banks = {"CDMD": fitlib.load_bank("CDMD"), "C2": fitlib.load_bank("C2")}
    print(f"banks loaded {time.time() - t0:.1f}s", flush=True)
    univ = fitlib.UniversalBank()
    print(f"universal bank loaded N={univ.N} {time.time() - t0:.1f}s", flush=True)
    bxs = U.B_COLUMNS

    jobs = []   # (label, proto, bank, alpha, amp, prior, Sbatches(nb,8,32) cell-or-voxel, vi, De, noise?)
    for r in runs:
        rid, kind, D = r["run_id"], r["kind"], float(r["D"])
        d = load_run(z, rid)
        Vc = d["meta"]["info"].get("geometry", {}).get("V_um3")
        alpha_p = D / 3.0
        if kind == "lattice":
            for pr in ("CDMD", "C2"):
                jobs.append((rid, "primary", pr, pr, 1.0, None, "bank", d["S"], None, None, True))
                jobs.append((rid, "amp", pr, pr, 1.0, (0.9, 1.1), "bank", d["S"], None, None, True))
                jobs.append((rid, "flat", pr, pr, 1.0, None, "flat", d["S"], None, None, False))
            continue
        if kind == "convergence":
            for pr in ("CDMD", "C2"):
                jobs.append((rid, "primary", pr, pr, alpha_p, None, "bank", d["S"], 0.80, D, False))
            for pr in U.PROTOCOLS:
                jobs.append((rid, "primary", "UNIV", pr, alpha_p, None, "bank", d["S"], 0.80, D, False))
            continue
        for pr in ("CDMD", "C2"):
            jobs.append((rid, "primary", pr, pr, alpha_p, None, "bank", d["S"], 0.80, D, True))
            jobs.append((rid, "amp", pr, pr, alpha_p, (0.9, 1.1), "bank", d["S"], 0.80, D, True))
            jobs.append((rid, "flat", pr, pr, alpha_p, None, "flat", d["S"], 0.80, D, True))
            jobs.append((rid, "vi65", pr, pr, alpha_p, None, "bank", d["S"], 0.65, D, False))
            jobs.append((rid, "vi90", pr, pr, alpha_p, None, "bank", d["S"], 0.90, D, False))
            for De in (1.0, 2.0, 3.0):
                if De != D:
                    jobs.append((rid, f"De{int(De)}", pr, pr, alpha_p, None, "bank", d["S"], 0.80, De, False))
            vi_d = 0.80 * Vc / V_ANCHOR_UM3
            if 0.40 <= vi_d <= 0.99:
                jobs.append((rid, "density", pr, pr, alpha_p, None, "bank", d["S"], vi_d, D, False))
            jobs.append((rid, "arith", pr, pr, alpha_p, None, "bank", arith_signal(d), 0.80, D, False))
            if D != 3.0:
                jobs.append((rid, "alpha1", pr, pr, 1.0, None, "bank", d["S"], 0.80, D, False))
        for pr in U.PROTOCOLS:
            jobs.append((rid, "primary", "UNIV", pr, alpha_p, None, "bank", d["S"], 0.80, D, True))
    print(f"{len(jobs)} fit jobs", flush=True)

    for i, (rid, cond, bname, pr, alpha, amp, prior, Sb, vi, De, want_noise) in enumerate(jobs):
        path = out / f"{rid}__{bname}__{pr}__{cond}.npz"
        if path.exists():
            continue
        Sv = Sb if vi is None else fitlib.voxel_signal(Sb, bxs[None, None, :], vi, De)
        m = rows_from_batches(nine(Sv, pr))                 # (17, 9)
        if want_noise:
            m = np.concatenate([m, m[:1] + noise], 0)       # (217, 9)
        bank = univ if bname == "UNIV" else banks[bname]
        meta = dict(run_id=rid, bank=bname, protocol=pr, condition=cond, alpha=alpha, amp=amp, prior=prior,
                    vi=vi, De=De, n_jk=16, n_noise=N_NOISE if want_noise else 0, noise_seed=NOISE_SEED)
        t1 = time.time()
        st = do_fit(path, m, bank, pr, alpha, amp, prior, meta)
        print(f"[{i + 1}/{len(jobs)}] {path.name} {st} {time.time() - t1:.1f}s", flush=True)
    print(f"all fits done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
