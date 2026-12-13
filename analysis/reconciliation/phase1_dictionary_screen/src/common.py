"""Shared definitions for the Phase 1 dictionary screen.

Everything here is read-only with respect to the repository: dictionaries are
loaded from data/libraries and never modified.  All arithmetic is float64.

Conventions
-----------
* A dictionary "entry" is one (geometry, k_io) atom.  A "geometry" is one
  nominal (rho, V) node; its realized intracellular fraction ``vi`` is stored
  per entry and is identical across the 51 k_io labels of a geometry
  (verified in s00_data_contract.py).
* Signal columns: col = 10 * pair_index + b_index, pair 0 = (delta 8, Delta 19 ms),
  pair 1 = (8, 49 ms); b_values = 0,1500,2300,2400,3450,4250,4750,6000,6750,9850.
* The production MADI posterior (scripts/fit_data.py --method bayes as used by
  analysis/cdmd_cohort/finegrid/fit_gm_cohort.py): candidates with realized
  vi in [0.40, 0.99], free-water atom excluded, quadrature prior weights,
  isotropic Gaussian likelihood with working width 0.010934 on the normalized
  signal, fixed S0 (b=0 column not fitted), posterior mean of k_io.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                      # phase1_dictionary_screen/
ROOT = WORK.parents[2]                  # repository root
LIBDIR = ROOT / "data" / "libraries"
LIB_ORIG = LIBDIR / "madi_cdmd_d8_D19-49.npz"
LIB_REF = LIBDIR / "madi_cdmd_d8_D19-49_rhoV2x.npz"
LIB_SOURCE = LIBDIR / "madi_dense_universal_remediated.npz"
RESULTS = WORK / "results"
FIGURES = WORK / "figures"
CONFIG = WORK / "config" / "phase1_config.json"

SIGMA_WORK = 0.010934                   # production working likelihood width
VI_MIN, VI_MAX = 0.40, 0.99
DELTAS = (19, 49)
B_VALUES = (0, 1500, 2300, 2400, 3450, 4250, 4750, 6000, 6750, 9850)


def col(Delta: int, b: int) -> int:
    """Column index of (Delta [ms], b [s/mm^2]) in the 20-column vectors."""
    return 10 * DELTAS.index(int(Delta)) + B_VALUES.index(int(b))


# ---------------------------------------------------------------------------
# Protocols.  shells = tuple of (Delta, b, n_directions).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Protocol:
    name: str
    shells: tuple
    role: str = ""

    @property
    def cols(self):
        return [col(D, b) for D, b, _ in self.shells]

    @property
    def ndirs(self):
        return np.array([n for _, _, n in self.shells], float)

    @property
    def n_dwi(self):
        return int(sum(n for _, _, n in self.shells))

    def label(self):
        s19 = [b for D, b, _ in self.shells if D == 19]
        s49 = [b for D, b, _ in self.shells if D == 49]
        return f"19:{','.join(map(str, s19)) or '-'} | 49:{','.join(map(str, s49)) or '-'}"


def P3(name, s19=(), s49=(), n=64, role="", nmap=None):
    nmap = nmap or {}
    sh = tuple((19, b, nmap.get((19, b), n)) for b in s19) + \
        tuple((49, b, nmap.get((49, b), n)) for b in s49)
    return Protocol(name, sh, role)


MAIN_PROTOCOLS = [
    P3("A1", (2400, 4750, 6000), (), 64, "single-time stress (19 ms), 192 DWI"),
    P3("A3", (2400, 6000), (4250,), 64, "fixed mixed-time reference, 192 DWI"),
    P3("SIX", (2400, 4750, 6000), (2300, 4250, 6750), 32, "six observed shells, primary challenger, 192 DWI"),
    P3("DC", (4750, 6000), (4250,), 64, "direct-contrast input shells, 192 DWI"),
    P3("MATCH", (2400, 4250, 6000), (2400, 4250, 6000), 32,
       "matched-weighting numerical control (19 ms 4250 not an acquired shell), 192 DWI"),
]
REPLAY_PROTOCOLS = [
    P3("A2", (), (2300, 4250, 6750), 64, "160-DWI replay arm", {(49, 2300): 32}),
    P3("A4", (4750,), (2300, 6750), 64, "160-DWI replay arm", {(49, 2300): 32}),
]
OBSERVED_64 = [(19, 2400), (19, 3450), (19, 4750), (19, 6000), (49, 4250), (49, 6750), (49, 9850)]


def mixed_triplets():
    """All 3-shell subsets of the seven observed 64-direction shells that use both times."""
    from itertools import combinations
    out = []
    for combo in combinations(OBSERVED_64, 3):
        times = {D for D, _ in combo}
        if len(times) < 2:
            continue
        s19 = tuple(b for D, b in combo if D == 19)
        s49 = tuple(b for D, b in combo if D == 49)
        name = "T_" + "_".join(f"{D}-{b}" for D, b in combo)
        out.append(P3(name, s19, s49, 64, "mixed triplet, 192 DWI"))
    return out


def all_protocols():
    return MAIN_PROTOCOLS + REPLAY_PROTOCOLS + mixed_triplets()


def protocol_by_name(name):
    for p in all_protocols():
        if p.name == name:
            return p
    raise KeyError(name)


def gradient_mT_m(Delta, b, delta=8.0, ref=(19, 6000, 290.0)):
    """Rectangular-lobe gradient amplitude scaled from the reference shell.

    b = gamma^2 G^2 delta^2 (Delta - delta/3); the reference (19 ms, 6000, 290 mT/m)
    is the value quoted in the decision record.  Ramps are ignored.
    """
    D0, b0, G0 = ref
    return G0 * np.sqrt((b / b0) * (D0 - delta / 3) / (Delta - delta / 3))


# ---------------------------------------------------------------------------
# Dictionary.
# ---------------------------------------------------------------------------
@dataclass
class Dictionary:
    path: Path
    K: np.ndarray          # (G, 51) k_io labels [s^-1]
    S: np.ndarray          # (G, 51, 20) normalized signals
    q: np.ndarray          # (G, 51) quadrature prior weights
    vi: np.ndarray         # (G,) realized intracellular fraction
    rho_nom: np.ndarray    # (G,) nominal density [cells/uL]
    V_nom: np.ndarray      # (G,) nominal volume [pL]
    rho_real: np.ndarray   # (G, 51) realized density
    V_real: np.ndarray     # (G, 51) realized volume
    interp: np.ndarray     # (G,) bool: geometry is interpolated (refined library)
    kgrid: np.ndarray      # (51,)
    meta: dict = field(default_factory=dict)

    @property
    def G(self):
        return self.K.shape[0]

    def kidx(self, k):
        j = np.flatnonzero(np.isclose(self.kgrid, k))
        if j.size != 1:
            raise KeyError(f"k_io {k} not on grid")
        return int(j[0])


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_dictionary(path=LIB_ORIG) -> Dictionary:
    """Load the supported cellular part of a protocol dictionary, grouped by geometry.

    Support = realized vi in [0.40, 0.99] and not free water, exactly as
    madi.library.candidate_selection_mask.  Each geometry must have all 51
    k_io labels, one realized vi, and the same k grid (asserted).
    """
    z = np.load(path)
    vis = z["vis"]
    free = z["is_free_water"]
    ok = (vis >= VI_MIN) & (vis <= VI_MAX) & ~free
    geo = np.c_[z["nominal_rhos"][ok], z["nominal_Vs"][ok]]
    g, inv, cnt = np.unique(geo, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    assert np.all(cnt == 51), "every supported geometry must carry 51 k_io labels"
    order = np.lexsort((z["kios"][ok], inv))           # by geometry then k
    def take(a):
        return np.asarray(a[ok][order], float)
    K = take(z["kios"]).reshape(-1, 51)
    assert np.all(K == K[0]), "k grid must be identical across geometries"
    vi = take(vis).reshape(-1, 51)
    assert np.all(np.ptp(vi, axis=1) == 0), "realized vi must be constant within geometry"
    S = np.asarray(z["vectors"][ok][order], float).reshape(K.shape[0], 51, -1)
    q = take(z["weights"]).reshape(-1, 51)
    rr = take(z["rhos"]).reshape(-1, 51)
    VV = take(z["Vs"]).reshape(-1, 51)
    interp = np.zeros(K.shape[0], bool)
    if "interpolated" in z.files:
        it = np.asarray(z["interpolated"][ok][order]).reshape(-1, 51)
        assert np.all(it == it[:, :1])
        interp = it[:, 0].astype(bool)
    return Dictionary(Path(path), K, S, q, vi[:, 0], g[:, 0].astype(float), g[:, 1].astype(float),
                      rr, VV, interp, K[0].copy(), meta=json.loads(str(z["build_metadata_json"])))


# ---------------------------------------------------------------------------
# Production estimator (posterior mean of k_io).
# ---------------------------------------------------------------------------
def posterior_mean(Y, Lc, logq, kvals, sigma, chunk=512, extras=False):
    """Posterior mean of k_io for each row of Y.

    Y: (n, m) observations; Lc: (N, m) candidate signals; logq: (N,) log prior;
    kvals: (N,) labels; sigma: scalar or (m,) per-column likelihood SD.
    Numerically stable: log-weights are shifted by their row maximum.
    Returns mean (and, with extras, posterior SD, n_eff, MAP index).
    """
    Y = np.atleast_2d(np.asarray(Y, float))
    sig = np.broadcast_to(np.asarray(sigma, float), (Y.shape[1],))
    Lw = Lc / sig
    Yw = Y / sig
    l2 = (Lw ** 2).sum(1)
    out = np.empty(len(Y))
    sd = np.empty(len(Y)); neff = np.empty(len(Y)); amax = np.empty(len(Y), int)
    for s in range(0, len(Y), chunk):
        y = Yw[s:s + chunk]
        sse = (y ** 2).sum(1)[:, None] + l2[None, :] - 2 * y @ Lw.T
        lw = logq[None, :] - 0.5 * np.clip(sse, 0, None)
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(1, keepdims=True)
        m1 = w @ kvals
        out[s:s + chunk] = m1
        if extras:
            sd[s:s + chunk] = np.sqrt(np.clip(w @ kvals ** 2 - m1 ** 2, 0, None))
            neff[s:s + chunk] = 1 / (w ** 2).sum(1)
            amax[s:s + chunk] = lw.argmax(1)
    if extras:
        return out, sd, neff, amax
    return out


def candidates(D: Dictionary, cols):
    """Flattened candidate matrix (production order is irrelevant to the posterior)."""
    Lc = D.S[:, :, cols].reshape(-1, len(cols))
    return Lc, np.log(D.q.ravel()), D.K.ravel()


# ---------------------------------------------------------------------------
# Measurement covariance scenarios (one sample, normalized signal units).
# ---------------------------------------------------------------------------
def thermal_sd(proto: Protocol, scale=1.0, sd64=0.005):
    """Illustrative shellwise thermal SD  scale * 0.005 * sqrt(64 / N_j)."""
    return scale * sd64 * np.sqrt(64.0 / proto.ndirs)


def sample_cov(proto: Protocol, ref_signal, *, scale=1.0, n_eff=1.0, baseline=0.0,
               coherent=0.0, angular=0.0, thermal=True):
    """Covariance of ONE sample's shell vector.

    Sigma = diag(sigma_th^2)/n_eff + diag((angular*s*sqrt(64/N))^2)
            + baseline^2 * s s^T + diag((coherent*s)^2)
    s = fixed reference signal (development median over the protocol columns),
    used identically for every hypothesis.  n_eff = inf gives the coherent-only limit.
    """
    s = np.asarray(ref_signal, float)
    m = len(s)
    C = np.zeros((m, m))
    if thermal and np.isfinite(n_eff):
        C += np.diag(thermal_sd(proto, scale) ** 2) / n_eff
    if angular:   # provisional angular-sampling error, coherent within a sample (not averaged by n_eff)
        C += np.diag((angular * s * np.sqrt(64.0 / proto.ndirs)) ** 2)
    if baseline:
        C += baseline ** 2 * np.outer(s, s)
    if coherent:
        C += np.diag((coherent * s) ** 2)
    return C


def whitener(C, rtol=1e-12):
    """Return (W, null_basis) with W C W^T = I on the support of C.

    For a singular C, W maps onto the range of C and null_basis spans the
    zero-variance directions (reported separately, never silently pseudo-inverted).
    """
    w, U = np.linalg.eigh(C)
    keep = w > rtol * max(w.max(), 1e-300)
    W = (U[:, keep] / np.sqrt(w[keep])).T
    return W, U[:, ~keep]


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=json_default)


# ---------------------------------------------------------------------------
# Read-only column access to the uncompressed 15 GB source library.
# ---------------------------------------------------------------------------
def source_member(name, path=LIB_SOURCE):
    """Memory-map one uncompressed .npy member of the source .npz (read-only)."""
    import zipfile
    zf = zipfile.ZipFile(path)
    info = zf.getinfo(name + ".npy")
    assert info.compress_type == 0, "member must be stored uncompressed"
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        h = f.read(30)
        nlen, xlen = int.from_bytes(h[26:28], "little"), int.from_bytes(h[28:30], "little")
        start = info.header_offset + 30 + nlen + xlen
        f.seek(start)
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        data_off = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data_off, shape=shape,
                     order="F" if fortran else "C")


SOURCE_PAIR_INDEX = {19: 382, 49: 412}
SOURCE_B_GRID = np.arange(0, 12001, 500.0)


# ---------------------------------------------------------------------------
# Amendment A1 (post-freeze, exploratory): designs containing 19 ms / b1500 at 32 directions.
# ---------------------------------------------------------------------------
B1500 = (19, 1500, 32)


def _shell_key(shells):
    return tuple(sorted(shells))


def amended_protocols(selected_triplets=None):
    """Equal-budget (192 DWI) designs with 19/1500 at 32 directions, deduplicated.

    Returns a list of (Protocol, aliases).  ``selected_triplets`` are names of the frozen
    original triplet selections; A3 is always included as a base.
    """
    cand = []
    six = protocol_by_name("SIX")
    for (D_, b, n) in six.shells:
        sh = tuple(s for s in six.shells if s != (D_, b, n)) + (B1500,)
        cand.append((f"SIXr{D_}-{b}", sh))
    cand.append(("A2+1500", ((19, 1500, 32), (49, 2300, 32), (49, 4250, 64), (49, 6750, 64))))
    cand.append(("A4+1500", ((19, 1500, 32), (19, 4750, 64), (49, 2300, 32), (49, 6750, 64))))
    bases = ["A3"] + list(dict.fromkeys(selected_triplets or []))
    for base in bases:
        p = protocol_by_name(base)
        for (D_, b, n) in p.shells:
            sh = tuple((d2, b2, 32 if (d2, b2) == (D_, b) else n2) for d2, b2, n2 in p.shells) + (B1500,)
            cand.append((f"{base}+1500r{D_}-{b}", sh))
    out, seen = [], {}
    for name, sh in cand:
        sh = tuple(sorted(sh))
        assert sum(n for _, _, n in sh) == 192, name
        k = _shell_key(sh)
        if k in seen:
            out[seen[k]][1].append(name)
            continue
        seen[k] = len(out)
        out.append((Protocol(name, sh, "amendment A1: b1500 design, 192 DWI"), [name]))
    return out


def _selected_triplets():
    f = RESULTS / "noisy" / "selection.json"
    if not f.exists():
        return []
    sel = json.loads(f.read_text())
    return [sel[k]["protocol"] for k in ("information_triplet", "practical_triplet", "conventional_triplet")]


def protocol_by_name(name):  # noqa: F811  (extends the original lookup to amended designs)
    for p in all_protocols():
        if p.name == name:
            return p
    for p, aliases in amended_protocols(_selected_triplets() if name not in ("SIX", "A3") else []):
        if name == p.name or name in aliases:
            return p
    raise KeyError(name)
