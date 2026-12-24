"""Parcel-level normalized signals and T(b) for every session, part, half and variant. usage: s03_parcels.py k n"""
import sys, numpy as np, json
from scipy.ndimage import distance_transform_edt
from c1common import *
from interp import *
VAR = ["prim", "strict", "voxnorm", "pvc", "sh0"]; INT = list(METHODS); NB = 200

def tcurve(S, m="logspline_log1p"):
    """S (17,) normalized -> [lnS19(2.5), lnS19(5), lnS49(2.5), lnS49(5)]; nan where undefined"""
    out = np.full(4, np.nan)
    for j, (b, s) in enumerate(((B19, S[1:9]), (B49, S[9:]))):
        try:
            v = METHODS[m](b, s, TARGETS); out[2*j:2*j+2] = np.where(v > 0, np.log(np.where(v > 0, v, 1)), np.nan)
        except ValueError: pass
    return out

def fast_spline(S):
    """vectorised primary interpolation over leading axes; S (...,17); used for the bootstrap"""
    from scipy.interpolate import CubicSpline
    r = []
    for b, s in ((B19, S[..., 1:9]), (B49, S[..., 9:])):
        k = b <= 10; y = np.log(np.where(s[..., k] > 0, s[..., k], np.nan)); y = np.concatenate([np.zeros(y.shape[:-1]+(1,)), y], -1)
        bad = ~np.isfinite(y).all(-1); y = np.where(np.isfinite(y), y, 0.)
        v = CubicSpline(np.log1p(np.r_[0, b[k]]), y, axis=-1)(np.log1p(TARGETS)); v[bad] = np.nan; r.append(v)
    return np.concatenate(r, -1)

def thickness(s, e):
    A, _ = load_lab(seg_t1(s, e)); ctx = np.isin(A, LABELS); wm = np.isin(A, WM)
    dw = distance_transform_edt(~wm); dc = distance_transform_edt(~((A == 0) | (A == 24))); th = dw + dc - 1
    mid = ctx & (np.abs(dw-dc) <= 1); return np.array([th[mid & (A == l)].mean() for l in LABELS])

def main(s, e, part):
    fo = WORK / f"par_{s}_{e}_{part}.npz"
    if fo.exists(): return
    d = np.load(WORK/f"sig_{s}_{e}_{part}.npz"); a = np.load(WORK/f"anat_{s}_{e}.npz"); vox, pm = d["vox"], d["pm"]
    H, n = d["half"].astype(np.float64), d["n"]; F = (H*n[:, :, None]).sum(0)/n.sum(0)[:, None]
    sets = [F, H[0], H[1]]                                                     # full, A, B
    g = {k: a[f"{part}_{k}"][vox] for k in ("fg", "fw", "fc", "fo", "fv", "fd", "dom", "seg")}
    x = np.broadcast_to(np.arange(a[part+"_shape"][0])[:, None, None], tuple(a[part+"_shape"])).reshape(-1)[vox]
    S = np.full((5, 3, NP, 17), np.nan); q = {k: np.full(NP, np.nan) for k in "nvox nseg edge fw fc fg snr b0 nneg_b0 pvc_n".split()}
    slab = (x < 2) | (x >= a[part+"_shape"][0]-2)
    for p in range(NP):
        i = np.flatnonzero(pm == p+1); st = i[g["fd"][i] >= .8]; sg = g["seg"] == p+1
        c = np.flatnonzero((g["dom"] == p+1) & (g["fd"] >= .1) & (g["fo"] <= .1) & ~slab); X = np.stack([g["fg"], g["fw"], g["fc"]], 1)[c]
        pinv = np.linalg.pinv(X)[0]
        for h, Y in enumerate(sets):
            m = Y[:, i].mean(1); S[0, h, p] = m/m[0]
            if len(st) >= 10: m = Y[:, st].mean(1); S[1, h, p] = m/m[0]
            z = Y[:, i]; good = z[0] > 0; S[2, h, p] = (z[:, good]/z[0, good]).mean(1)
            m = Y[:, c] @ pinv; S[3, h, p] = m/m[0]
        z = F[0, i]; q["nvox"][p] = len(i); q["nseg"][p] = sg.sum(); q["edge"][p] = slab[sg].mean(); q["nneg_b0"][p] = (z <= 0).sum()
        for k in ("fw", "fc", "fg"): q[k][p] = g[k][i].mean()
        q["snr"][p] = np.median(z/np.maximum(d["sd0"][i], 1e-9)); q["b0"][p] = z.mean(); q["pvc_n"][p] = len(c)
    # per-volume parcel series: SH l=0 powder average, and the direction bootstrap
    ser, sid, hv, w0 = d["ser"], d["sid"], d["hv"], d["w0"]
    for h in range(3):
        for k in range(17):
            i = np.flatnonzero((sid == k) & ((hv == h-1) if h else True)); w = w0[i]/w0[i].sum(); S[4, h, :, k] = w @ ser[i, :NP]
        S[4, h] /= S[4, h, :, :1].copy()
    rng = np.random.default_rng(3); bs = np.zeros((NB, NP+3, 17))
    for k in range(17):
        i = np.flatnonzero(sid == k); bs[:, :, k] = ser[i][rng.integers(0, len(i), (NB, len(i)))].mean(1)
    se_shell = (bs[:, :NP]/bs[:, :NP, :1]).std(0, ddof=1); L = fast_spline(bs[:, :NP]/bs[:, :NP, :1]); se_L = np.nanstd(L, 0, ddof=1)
    Tb = L[..., 2:]-L[..., :2]; se_T = np.nanstd(Tb, 0, ddof=1); cov_T = np.array([np.cov(Tb[:, p, 0], Tb[:, p, 1])[0, 1] for p in range(NP)])
    ctl = np.stack([ser[sid == k][:, NP:].mean(0) for k in range(17)], 1)          # ventricle, deep WM, air: raw means
    Y = np.array([[[[tcurve(S[v, h, p], m) for p in range(NP)] for h in range(3)] for v in range(5)] for m in INT])   # (5 int,5 var,3,NP,4)
    adc = np.stack([[-np.polyfit(np.r_[0, B19[:3]], np.r_[0, np.log(S[0, h, p, 1:4])], 1)[0] for p in range(NP)] for h in range(3)])
    adc49 = np.stack([[-np.polyfit(np.r_[0, B49[:2]], np.r_[0, np.log(S[0, h, p, 9:11])], 1)[0] for p in range(NP)] for h in range(3)])
    neg = d["neg"]
    np.savez(fo, S=S, Y=Y, se_shell=se_shell, se_L=se_L, se_T=se_T, cov_T=cov_T, ctl=ctl, adc=adc, adc49=adc49, thick=thickness(s, e), curv=a["curv"],
             vol=a["vol_mm3"], neg=neg, **q); print(s, e, part, flush=True)
if __name__ == "__main__":
    k, m = int(sys.argv[1]), int(sys.argv[2]); jobs = [(s, e, p) for p in ("real", "mag") for s, e in SESSIONS]
    for j in jobs[k::m]: main(*j)
