"""Stage 2 fitting library (lead-owned). Read-only use of the repository's banks.

Banks
  CDMD  : analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz   (delta 8, Delta 19/49; 2x rho/V refined)
  C2    : analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz   (delta 6, Delta 13/30; 2x rho/V refined)
  UNIV  : data/libraries/madi_dense_universal_remediated.npz (unrefined; 8 pairs cached by cache_universal.py)
All loaded through `pas.Lib` semantics: PCHIP of log S along b, v_i in [0.40, 0.99], prior q = bank weights
(rho V dlogrho dlogV dk), D0 = 3 with the alpha scaling law for D0' = alpha*3.

Signals are 9-shell powder means normalised to b = 0 (DESIGN §4). Noise scale per shell:
sigma_m * sqrt(64 / N_dir)  (sigma_m for 64-direction shells, sigma_m*sqrt(2) for 32-direction shells).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))
import pas  # noqa: E402  (read-only helper module)

from ccv import units as U  # noqa: E402

BANK_PATHS = {
    "CDMD": REPO / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz",
    "C2": REPO / "analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz",
}
UNIVERSAL_PATH = REPO / "data/libraries/madi_dense_universal_remediated.npz"
UNIVERSAL_PAIR_INDEX = {(6.0, 13.0): 277, (6.0, 19.0): 283, (6.0, 30.0): 294, (6.0, 49.0): 313,
                        (8.0, 13.0): 376, (8.0, 19.0): 382, (8.0, 30.0): 393, (8.0, 49.0): 412}
UNIVERSAL_CACHE = STUDY / "local_cache" / "universal_8pairs.npz"
CHI2_9_95 = 16.918977604620448   # chi-square 95th percentile, 9 dof
EDGE_FACTOR = 1.4                 # V within a factor 1.4 of the bank's V extremes = edge region


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def protocol_shells(protocol: str):
    """[(delta, Delta, b, pair_index, b_column)] for the 9 acquired shells (short separation first)."""
    ps, pl = U.PROTOCOLS[protocol]
    out = []
    for p, b in U.nine_shell_columns(ps, pl):
        d, D = U.TIMING_PAIRS[p]
        out.append((float(d), float(D), float(U.B_COLUMNS[b]), p, b))
    return out


def shell_sigma(sigma_m: float = U.SIGMA_M) -> np.ndarray:
    return sigma_m * np.sqrt(64.0 / U.N_DIR_9)


# ----------------------------------------------------------------------------------------- banks
class Bank:
    """Common interface: kio, rho (1e6/uL), V (pL), vi, q (prior), N, signals(shells, alpha), true_params(alpha)."""

    name = "?"

    def true_params(self, alpha=1.0):
        return dict(kio=self.kio, rho=self.rho * alpha ** -1.5, V=self.V * alpha ** 1.5, vi=self.vi)


class PasBank(Bank):
    def __init__(self, protocol: str):
        self.name = protocol
        self.path = BANK_PATHS[protocol]
        self.lib = pas.Lib(self.path)
        L = self.lib
        self.kio, self.rho, self.V, self.vi, self.q, self.N = L.kio, L.rho, L.V, L.vi, L.q, L.N
        self.delta = float(L.pd[0])
        assert np.allclose(L.pd, self.delta)

    def signals(self, shells, alpha=1.0):
        for d, D, b, *_ in shells:
            if abs(d - self.delta) > 1e-9:
                raise ValueError(f"bank {self.name} has delta {self.delta}, shell asks {d}")
        return self.lib.signals([(D, b) for d, D, b, *_ in shells], alpha)


def cache_universal(n_rows=None, out=UNIVERSAL_CACHE, log=print):
    """Extract the 8 timing pairs of the universal bank into a small npz (read-only on the source)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from prepare_protocol_library import member_memmap  # noqa: E402
    src = UNIVERSAL_PATH
    vec = member_memmap(src, "vectors")
    bg = np.asarray(member_memmap(src, "b_values"), float)
    nb = bg.size
    pairs = sorted(UNIVERSAL_PAIR_INDEX.items(), key=lambda kv: kv[1])
    cols = np.concatenate([np.arange(i * nb, (i + 1) * nb) for _, i in pairs])
    n = vec.shape[0] if n_rows is None else int(n_rows)
    blk = np.empty((n, cols.size))
    step = 256
    for r0 in range(0, n, step):
        blk[r0:r0 + step] = np.asarray(vec[r0:min(n, r0 + step)])[:, cols]
        if log and r0 % (step * 16) == 0:
            log(f"universal cache rows {r0}/{n}")
    arrs = {k: np.asarray(member_memmap(src, k))[:n] for k in
            ("kios", "rhos", "Vs", "vis", "weights", "is_free_water")}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, vectors=blk.reshape(n, len(pairs), nb), b_values=bg,
             pair_dD=np.array([k for k, _ in pairs]), pair_index=np.array([i for _, i in pairs]),
             n_rows=n, source_bytes=src.stat().st_size, **arrs)
    tmp.replace(out)
    return out


class UniversalBank(Bank):
    def __init__(self, cache=UNIVERSAL_CACHE, vi_min=0.40, vi_max=0.99):
        self.name = "UNIV"
        z = np.load(cache)
        ok = (~z["is_free_water"]) & (z["vis"] >= vi_min) & (z["vis"] <= vi_max)
        self.kio = z["kios"][ok].astype(float)
        self.rho = z["rhos"][ok] / 1e6
        self.V = z["Vs"][ok].astype(float)
        self.vi = z["vis"][ok].astype(float)
        q = z["weights"][ok].astype(float)
        self.q = q / q.sum()
        self.N = int(ok.sum())
        self.bg = z["b_values"].astype(float)
        self.pairs = [tuple(map(float, p)) for p in z["pair_dD"]]
        logS = np.log(np.clip(z["vectors"][ok], 1e-12, None))
        self.itp = {p: PchipInterpolator(self.bg, logS[:, i, :], axis=1) for i, p in enumerate(self.pairs)}

    def signals(self, shells, alpha=1.0):
        cols = []
        for d, D, b, *_ in shells:
            assert alpha * b <= self.bg[-1] + 1e-6
            cols.append(np.exp(self.itp[(float(d), float(D))](alpha * b)))
        return np.stack(cols, 1)


def load_bank(protocol: str) -> Bank:
    if protocol in BANK_PATHS:
        return PasBank(protocol)
    return UniversalBank()


# ----------------------------------------------------------------------------------------- fitting
def _wquantile(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c = c / c[-1]
    return np.array([x[o][min(np.searchsorted(c, q), len(c) - 1)] for q in qs])


def fit(m, bank: Bank, shells, alpha=1.0, amp=None, prior="bank", sigma=None, want_profile=False):
    """Fit (n, 9) signals. Returns a list of dicts (one per row).

    amp=None: fixed amplitude S0 = 1 (primary). amp=(lo, hi): flat amplitude prior, marginalised for the
    posterior and profiled (clipped) for the minimum loss.  prior: "bank" (q) or "flat" (q / (rho V)).
    """
    m = np.atleast_2d(np.asarray(m, float))
    sig = shell_sigma() if sigma is None else np.asarray(sigma, float)
    Lsig = bank.signals(shells, alpha)
    P = bank.true_params(alpha)
    q = bank.q if prior == "bank" else bank.q / (P["rho"] * P["V"])
    q = q / q.sum()
    lnV = np.log(P["V"])
    k = P["kio"]
    k0 = k == 0
    kmax = k == k.max()
    Vlo, Vhi = P["V"].min() * EDGE_FACTOR, P["V"].max() / EDGE_FACTOR
    edge = (P["V"] <= Vlo) | (P["V"] >= Vhi)
    ll = pas.loglik(m, Lsig, sig, amp)
    chi_min, imin, amin = pas.profile_chi2(m, Lsig, sig, amp)
    X = m / sig
    Y = Lsig / sig
    out = []
    for r in range(m.shape[0]):
        w = q * np.exp(ll[r] - ll[r].max())
        w = w / w.sum()
        vq = _wquantile(lnV, w, [0.025, 0.16, 0.5, 0.84, 0.975])
        kq = _wquantile(k, w, [0.025, 0.5, 0.975])
        # profile over k = 0 (minimum chi2 among exchange-free members)
        if amp is None:
            chi_all = ((X[r][None, :] - Y) ** 2).sum(1)
        else:
            xy = Y @ X[r]
            yy = (Y ** 2).sum(1)
            a = np.clip(xy / yy, amp[0], amp[1])
            chi_all = np.clip((X[r] ** 2).sum() - 2 * a * xy + a * a * yy, 0, None)
        d = dict(
            lnV_q025=vq[0], lnV_q16=vq[1], lnV_med=vq[2], lnV_q84=vq[3], lnV_q975=vq[4],
            V_app=float(np.exp(vq[2])),
            # AMENDMENT A16 (post hoc): continuous posterior summaries; the median above is quantized to the
            # bank's ln V nodes (step 0.077), so its jackknife spread is not a valid Monte Carlo error.
            lnV_mean=float((w * lnV).sum()),
            lnV_sd=float(np.sqrt(max((w * lnV ** 2).sum() - (w * lnV).sum() ** 2, 0.0))),
            k_mean=float((w * k).sum()),
            k_q025=kq[0], k_med=kq[1], k_q975=kq[2], k_mass0=float(w[k0].sum()),
            k_mass_max=float(w[kmax].sum()),
            edge_mass=float(w[edge].sum()),
            chi2_min=float(chi_min[r]), imin=int(imin[r]), amp_min=float(amin[r]),
            V_min=float(P["V"][imin[r]]), k_min=float(k[imin[r]]), vi_min=float(P["vi"][imin[r]]),
            dchi2_k0=float(chi_all[k0].min() - chi_min[r]) if k0.any() else float("nan"),
            acceptable=bool(chi_min[r] <= CHI2_9_95),
            n_eff=float(1.0 / (w ** 2).sum()),
        )
        if want_profile:
            keys = np.round(lnV, 3)
            uk, inv = np.unique(keys, return_inverse=True)
            prof = np.full(uk.size, np.inf)
            np.minimum.at(prof, inv, chi_all)
            d["profile_lnV"] = uk
            d["profile_chi2"] = prof
        out.append(d)
    return out


def shared_fit_loss(m_a, bank_a, shells_a, m_b, bank_b, shells_b, alpha=1.0):
    """Minimum over a common parameter set of L_a + L_b versus the sum of separate minima (DESIGN §4).

    The two banks must index the same (rho, V, k) nodes; members are matched on rounded (log rho, log V, k).
    Returns dict(L_shared, L_sep, dL, n_matched).
    """
    sig = shell_sigma()
    La = (((np.asarray(m_a)[None, :] - bank_a.signals(shells_a, alpha)) / sig) ** 2).sum(1)
    Lb = (((np.asarray(m_b)[None, :] - bank_b.signals(shells_b, alpha)) / sig) ** 2).sum(1)

    def key(bk):
        return np.round(np.log(bk.rho), 4), np.round(np.log(bk.V), 4), np.round(bk.kio, 4)

    ka = dict(zip(zip(*key(bank_a)), range(bank_a.N)))
    ib, ia = [], []
    for j, kk in enumerate(zip(*key(bank_b))):
        i = ka.get(kk)
        if i is not None:
            ia.append(i)
            ib.append(j)
    ia, ib = np.array(ia), np.array(ib)
    Ls = float((La[ia] + Lb[ib]).min()) if ia.size else float("nan")
    Lsep = float(La.min() + Lb.min())
    return dict(L_shared=Ls, L_sep=Lsep, dL=Ls - Lsep, n_matched=int(ia.size))


def voxel_signal(S_cell, b_s_mm2, vi=0.80, De=3.0):
    """DESIGN §2.4: S = vi S_cell + (1 - vi) exp(-b De), b in s/mm^2."""
    b = np.asarray(b_s_mm2, float) / 1000.0
    return vi * np.asarray(S_cell, float) + (1.0 - vi) * np.exp(-b * De)
