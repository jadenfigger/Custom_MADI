"""Shared Stage-2 machinery: data, column metadata, noise model, protocols, surrogate, Fisher.

Everything reads the Sol archive `data/neuropil_pilot_merged.npz` (OUTPUT_VERSION 2) and the Stage-1 encoding set.
Outputs go to analysis/neuropil_waveform_pilot/outputs/stage2/.
"""
from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit, prange

PILOT = Path(__file__).resolve().parents[1]
DATA = PILOT / "data" / "neuropil_pilot_merged.npz"
QC = PILOT / "data" / "neuropil_pilot_sol_qc.json"
ENC_JSON = PILOT / "sim" / "encodings" / "encodings.json"
OUT = PILOT / "outputs" / "stage2"
OUT.mkdir(parents=True, exist_ok=True)

PARAMS = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i")
LO = np.array([0.45, 0.0, 3.0, 0.0, 1.5])
HI = np.array([0.88, 1.0, 10.0, 0.06, 3.0])
SPAN = HI - LO
N_SOBOL = 1024
ARCHETYPES = ("cortical_GM", "deep_WM", "glioma_core", "infiltrated_edema")

# ---------------------------------------------------------------- noise model (brief, Stage 2 item 2)
T2_REF, T1_REF, TE_REF, SNR_REF = 75.0, 1300.0, 70.0, 50.0
T2_COMP = dict(soma=80.0, neurite=65.0, ecs=100.0)  # compartment-T2 stress test
TOTAL_VOLUMES = 180


def sigma_vol(te_ms, t_m_ms=0.0, stimulated=False, snr=SNR_REF):
    """Per-volume noise sd in units of the b=0 signal at TE_REF (T2 = 75 ms, T1 = 1300 ms)."""
    s = (2.0 if stimulated else 1.0) / snr * math.exp((te_ms - TE_REF) / T2_REF)
    if stimulated:
        s *= math.exp(t_m_ms / T1_REF)
    return s


# ---------------------------------------------------------------- data
def load_merged():
    z = np.load(DATA, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    assert np.array_equal(d["point_id"], np.arange(d["theta"].shape[0]))
    from analysis.neuropil_waveform_pilot.sim import manifest as M
    man = M.build_manifest()
    d["label"] = np.asarray(man["label"])
    d["kind"] = np.asarray(man["kind"])
    return d


def load_columns():
    meta = json.loads(ENC_JSON.read_text())["columns"]
    cols = []
    for c in meta:
        fam = c["family"]
        te = c.get("TE") or c.get("TE_min")
        stim = fam == "FEXI_DDE_Clinical80"
        if stim:  # stimulated echo: transverse time = filter block (no EPI) + readout block (with EPI)
            te = float(c["T_trans_f"]) + float(c["T_trans_r"])
        cols.append(dict(c, te_eff=(float(te) if te is not None else float("nan")), stim=stim,
                         t_m_eff=float(c.get("t_m") or 0.0), b=float(c.get("b_total") or 0.0)))
    return cols


# ---------------------------------------------------------------- protocols (rows = acquisitions)
@dataclass
class Protocol:
    name: str
    col: np.ndarray        # (R,) column index into the 152 simulated columns
    te: np.ndarray         # (R,) transverse time per row, ms
    t_m: np.ndarray        # (R,) storage time (stimulated echo), ms
    stim: np.ndarray       # (R,) bool
    n_vol: np.ndarray      # (R,) volumes (float allowed for continuous designs)
    note: str = ""
    tags: list = field(default_factory=list)

    def sigma(self, snr=SNR_REF):
        sv = np.array([sigma_vol(te, tm, st, snr) for te, tm, st in zip(self.te, self.t_m, self.stim)])
        return sv / np.sqrt(np.maximum(self.n_vol, 1e-12))

    def summary(self):
        return dict(name=self.name, n_rows=int(len(self.col)), n_volumes=float(self.n_vol.sum()),
                    te_range=[float(self.te.min()), float(self.te.max())], note=self.note)


def _alloc(weights, total):
    """Largest-remainder integer allocation of `total` volumes proportional to weights (>= 1 per positive weight)."""
    w = np.asarray(weights, float)
    q = w / w.sum() * total
    n = np.floor(q).astype(int)
    rem = total - n.sum()
    order = np.argsort(-(q - n))
    n[order[:rem]] += 1
    return n


def candidate_rows(cols):
    """All 80 mT/m acquisition rows: b0 (TE 71), PGSE_Clinical80, LTE/STE, FEXI filtered, FEXI b_f=0 at each t_m."""
    rows = []
    rows.append((0, 71.0, 0.0, False, "b0_TE71"))
    for i, c in enumerate(cols):
        f = c["family"]
        if f in ("PGSE_Clinical80", "BTensor_Clinical80"):
            rows.append((i, c["te_eff"], 0.0, False, c["label"]))
        elif f == "FEXI_DDE_Clinical80":
            if c["config"] == "readout_only":
                for tm in (15.0, 50.0, 120.0, 250.0):  # b_f = 0 references acquired with the full STE timing
                    rows.append((i, c["te_eff"], tm, True, f"{c['label']}_tm{tm:g}"))
            else:
                rows.append((i, c["te_eff"], c["t_m_eff"], True, c["label"]))
    return rows


def _proto(name, rows, n_vol, note="", tags=None):
    r = list(zip(*rows))
    return Protocol(name, np.array(r[0], int), np.array(r[1], float), np.array(r[2], float), np.array(r[3], bool),
                    np.asarray(n_vol, float), note, list(r[4]) if tags is None else tags)


def build_protocols(cols, total=TOTAL_VOLUMES, b0_frac=0.1):
    """Equal-scan-time protocols (180 volumes, equal TR assumed). Returns dict name -> Protocol."""
    nb0 = int(round(b0_frac * total))
    P = {}
    # (a) Connectome A8 PGSE (300 mT/m reference ceiling)
    a8 = [i for i, c in enumerate(cols) if c.get("scanner") == "A8" and c["b"] > 0]
    te0 = min(cols[i]["te_eff"] for i in a8)
    rows = [(0, te0, 0.0, False, "b0")] + [(i, cols[i]["te_eff"], 0.0, False, cols[i]["label"]) for i in a8]
    P["Connectome_PGSE_A8"] = _proto("Connectome_PGSE_A8", rows, [nb0] + list(_alloc(np.ones(len(a8)), total - nb0)),
                                     "A8 delta 8 ms, Delta 19/49 ms, b 350-9850 (feasible <= 300 mT/m), equal volumes")
    # (b) Clinical 80 mT/m multi-Delta PGSE
    cl = [i for i, c in enumerate(cols) if c["family"] == "PGSE_Clinical80"]
    te0 = min(cols[i]["te_eff"] for i in cl)
    rows = [(0, te0, 0.0, False, "b0")] + [(i, cols[i]["te_eff"], 0.0, False, cols[i]["label"]) for i in cl]
    P["Clinical80_PGSE"] = _proto("Clinical80_PGSE", rows, [nb0] + list(_alloc(np.ones(len(cl)), total - nb0)),
                                  "5 (delta, Delta) x 6 b <= 3000, each at its own minimum TE, equal volumes")
    # (c) LTE + STE (matched TE 88/104) + FEXI par/orth across t_m: half the non-b0 volumes each
    bt = [i for i, c in enumerate(cols) if c["family"] == "BTensor_Clinical80" and c["b"] > 0]
    fx = [r for r in candidate_rows(cols) if r[3]]
    rows = [(0, 88.0, 0.0, False, "b0")] + [(i, cols[i]["te_eff"], 0.0, False, cols[i]["label"]) for i in bt] + fx
    half = (total - nb0) // 2
    n = [nb0] + list(_alloc(np.ones(len(bt)), half)) + list(_alloc(np.ones(len(fx)), total - nb0 - half))
    P["Clinical80_LTE_STE_FEXI"] = _proto("Clinical80_LTE_STE_FEXI", rows, n,
                                          "LTE+STE at TE 88/104 (b 400-2500) and FEXI b_f 0/1500/2000, t_m 15-250, par+orth")
    return P


# ---------------------------------------------------------------- surrogate
@njit(parallel=True, fastmath=False, cache=True)
def _gp_eval(xq, xt, inv_l2, alpha, amp, ymean, ystd, want_jac, out_c, out_j):
    """c_k(x) = ymean_k + ystd_k * amp_k * sum_i alpha_ik exp(-0.5 sum_d (x_d - xt_id)^2 inv_l2_kd); optional Jacobian."""
    n, D = xq.shape
    N = xt.shape[0]
    K = alpha.shape[1]
    for q in prange(n):
        for k in range(K):
            acc = 0.0
            g0 = 0.0
            g1 = 0.0
            g2 = 0.0
            g3 = 0.0
            g4 = 0.0
            for i in range(N):
                s = 0.0
                for d in range(D):
                    t = xq[q, d] - xt[i, d]
                    s += t * t * inv_l2[k, d]
                e = alpha[i, k] * math.exp(-0.5 * s)
                acc += e
                if want_jac:
                    g0 -= e * (xq[q, 0] - xt[i, 0]) * inv_l2[k, 0]
                    g1 -= e * (xq[q, 1] - xt[i, 1]) * inv_l2[k, 1]
                    g2 -= e * (xq[q, 2] - xt[i, 2]) * inv_l2[k, 2]
                    g3 -= e * (xq[q, 3] - xt[i, 3]) * inv_l2[k, 3]
                    g4 -= e * (xq[q, 4] - xt[i, 4]) * inv_l2[k, 4]
            sc = ystd[k] * amp[k]
            out_c[q, k] = ymean[k] + sc * acc
            if want_jac:
                out_j[q, k, 0] = sc * g0
                out_j[q, k, 1] = sc * g1
                out_j[q, k, 2] = sc * g2
                out_j[q, k, 3] = sc * g3
                out_j[q, k, 4] = sc * g4


def to_unit(theta):
    return (np.asarray(theta, float) - LO) / SPAN


def pooled_mc_cov(S_ens, idx):
    """Pooled covariance of the point MEAN (cov over 16 ensembles / 16), averaged over points idx; (C, C)."""
    E = S_ens.shape[1]
    acc = None
    for i in idx:
        X = S_ens[i].astype(np.float64)
        Xc = X - X.mean(0)
        c = Xc.T @ Xc / (E - 1) / E
        acc = c if acc is None else acc + c
    return acc / len(idx)


class Surrogate:
    """Noise-whitened PCA + independent ARD-RBF GPs per retained component (b=0 column fixed at 1)."""

    def __init__(self, mean, Wm, Winv, V, gp_params, xt, rank, info):
        self.mean, self.Wm, self.Winv, self.V = mean, Wm, Winv, V
        self.xt = xt
        self.rank = rank
        self.info = info
        self.inv_l2 = np.ascontiguousarray(gp_params["inv_l2"][:rank])
        self.alpha = np.ascontiguousarray(gp_params["alpha"][:, :rank])
        self.amp = np.ascontiguousarray(gp_params["amp"][:rank])
        self.ymean = np.ascontiguousarray(gp_params["ymean"][:rank])
        self.ystd = np.ascontiguousarray(gp_params["ystd"][:rank])
        self.B = (V[:, :rank].T @ Winv)  # (r, C-1): component -> whitened-back signal

    def coeffs(self, theta, jac=False, chunk=65536):
        x = to_unit(np.atleast_2d(theta))
        n = x.shape[0]
        c = np.empty((n, self.rank))
        j = np.empty((n, self.rank, 5)) if jac else np.empty((1, self.rank, 5))
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            jj = j[s:e] if jac else j
            _gp_eval(np.ascontiguousarray(x[s:e]), self.xt, self.inv_l2, self.alpha, self.amp, self.ymean,
                     self.ystd, jac, c[s:e], jj)
        return (c, j) if jac else c

    def predict(self, theta, jac=False):
        """S_hat (n, C) [and dS/dtheta (n, C, 5) in physical units]."""
        if jac:
            c, j = self.coeffs(theta, True)
        else:
            c = self.coeffs(theta)
        S = np.empty((c.shape[0], self.mean.size + 1))
        S[:, 0] = 1.0
        S[:, 1:] = self.mean + c @ self.B
        if not jac:
            return S
        J = np.zeros((c.shape[0], self.mean.size + 1, 5))
        J[:, 1:, :] = np.einsum("nrd,rc->ncd", j, self.B) / SPAN[None, None, :]
        return S, J

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        return obj


def fit_gps(x, Y, kernels=None, n_restarts=1, seed=0):
    """Fit one ARD-RBF GP (+ white noise) per column of Y on unit-cube inputs x. Returns params dict + kernels."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    N, K = Y.shape
    out = dict(inv_l2=np.zeros((K, 5)), alpha=np.zeros((N, K)), amp=np.zeros(K), ymean=np.zeros(K),
               ystd=np.zeros(K), noise=np.zeros(K), lml=np.zeros(K))
    fitted = []
    for k in range(K):
        if kernels is None:
            kern = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.full(5, 0.5), (0.02, 50.0)) + \
                WhiteKernel(1e-3, (1e-8, 1.0))
            gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=seed)
        else:
            gp = GaussianProcessRegressor(kernels[k], normalize_y=True, optimizer=None)
        gp.fit(x, Y[:, k])
        kk = gp.kernel_
        ck, rbf, wk = kk.k1.k1, kk.k1.k2, kk.k2
        out["inv_l2"][k] = 1.0 / np.asarray(rbf.length_scale) ** 2
        out["alpha"][:, k] = gp.alpha_.ravel()
        out["amp"][k] = ck.constant_value
        out["ymean"][k] = float(np.atleast_1d(gp._y_train_mean)[0])
        out["ystd"][k] = float(np.atleast_1d(gp._y_train_std)[0])
        out["noise"][k] = wk.noise_level
        out["lml"][k] = gp.log_marginal_likelihood_value_
        fitted.append(kk)
    return out, fitted


def whitening(cov, floor_rel=1e-6):
    w, U = np.linalg.eigh(cov)
    w = np.maximum(w, w.max() * floor_rel)
    Wm = U @ np.diag(w ** -0.5) @ U.T
    Winv = U @ np.diag(w ** 0.5) @ U.T
    return Wm, Winv, w


# ---------------------------------------------------------------- Fisher
def fisher_crlb(J, S, sigma):
    """S0-marginalised CRLB. J (n, R, 5) row Jacobians, S (n, R) row signals, sigma (R,).

    Model y_r = S0 * S_r(theta) + eps_r, eps ~ N(0, sigma_r^2), evaluated at S0 = 1. Returns cov (n, 5, 5)
    (Schur complement of the 6x6 Fisher matrix).
    """
    G = np.concatenate([J, S[:, :, None]], axis=2) / sigma[None, :, None]
    F = np.einsum("nri,nrj->nij", G, G)
    try:
        C = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(F)
    return C[:, :5, :5], F


def rel_crlb(cov, theta, floor=None):
    sd = np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0, None))
    th = np.abs(np.asarray(theta, float))
    if floor is not None:
        th = np.maximum(th, floor)
    return 100.0 * sd / th


def corr(cov, i, j):
    return cov[:, i, j] / np.sqrt(cov[:, i, i] * cov[:, j, j])


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def dump(name, obj):
    p = OUT / name
    p.write_text(json.dumps(jsonable(obj), indent=2))
    return p
