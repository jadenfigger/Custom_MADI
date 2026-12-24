"""Occipital MEGA-PRESS (3 T, TE 68 ms, 27 ml): stream -> coil-combined transients -> GABA+ and Glx fits. Opens no MEG or diffusion value.
usage: s07_mrs.py stream [threads] [sub ...] | s07_mrs.py fit"""
import json, shutil, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from w1 import *
OUT = PRIV / 'mrs'; F0 = 123.2542; gate = threading.Semaphore(1)

def fid(path):
    import mapvbvd
    x = mapvbvd.mapVBVD(str(path), quiet=True); x = x[-1] if isinstance(x, list) else x; im = x.image; im.squeeze = True; d = np.asarray(im['']); h = x.hdr.MeasYaps      # Col, Cha, Eco, Set
    pos = [float(h.get(('sSpecPara', 'sVoI', 'sPosition', k), 0) or 0) for k in ('dSag', 'dCor', 'dTra')]; nor = [float(h.get(('sSpecPara', 'sVoI', 'sNormal', k), 0) or 0) for k in ('dSag', 'dCor', 'dTra')]
    return d, dict(dwell=h[('sRXSPEC', 'alDwellTime', '0')] * 1e-9, f0=h[('sTXSPEC', 'asNucleusInfo', '0', 'lFrequency')] / 1e6, te=h[('alTE', '0')], tr=h[('alTR', '0')], pos=pos, normal=nor, rot=float(h.get(('sSpecPara', 'sVoI', 'dInPlaneRot'), 0) or 0), freecut=int(im.freeParam[0][0]) if hasattr(im, 'freeParam') and np.size(im.freeParam) else 0)

def one(sub, R, tab):
    if (OUT / f'{sub}.npz').exists(): return f'{sub} cached'
    if shutil.disk_usage(ROOT).free < 40e9: return f'{sub} SKIPPED low disk'
    b = f'{sub}/ses-05/mrs/{sub}_ses-05_acq-mega_voi-occipital_'
    if b + 'svs.dat' not in tab.index or b + 'ref.dat' not in tab.index: return f'{sub} no occipital scan'
    fr, fs = R.fetch(b + 'ref.dat', tab), R.fetch(b + 'svs.dat', tab)
    with gate:
        w, hw = fid(fr); m, hs = fid(fs); assert w.ndim == 4 and m.ndim == 4, (w.shape, m.shape); a = w.mean((2, 3)); k0 = int(np.abs(a).mean(1)[:200].argmax()); c = a[k0:k0+20].mean(0); c = c.conj() / np.sum(np.abs(c)**2)
        np.savez(OUT / f'{sub}.npz', met=np.einsum('tces,c->est', m, c), ref=np.einsum('tces,c->est', w, c), k0=k0, hdr=json.dumps(hs), hdr_ref=json.dumps(hw), n_col=m.shape[0])
    for f in (fr, fs): f.unlink()                             # our own copies; re-fetchable by checksum
    return f'{sub} ok {m.shape} k0 {k0}'

# ---- fitting (Gannet-style Gaussian model of the edited difference spectrum) ----
NZ = 16384
def spec(f, dw, lb=3.):
    t = np.arange(f.shape[-1]) * dw; return np.fft.fftshift(np.fft.fft(f * np.exp(-np.pi * lb * t), NZ, axis=-1), axes=-1)
def ax(dw, f0): return 4.68 + np.fft.fftshift(np.fft.fftfreq(NZ, dw)) / f0

def shift(f, hz, ph, dw): t = np.arange(f.shape[-1]) * dw; return f * np.exp(2j * np.pi * hz * t + 1j * ph)
def align(x, ref, dw, n=200):                                # header dwell is for 2x oversampled data; the reader removes oversampling. Time-domain spectral registration, first 0.1 s
    r = ref[:n]; out = []
    for f in x:
        fun = lambda p: (lambda d: np.r_[d.real, d.imag])(shift(f[:n], p[0], p[1], dw) - r) / np.abs(r).max()
        best = min((least_squares(fun, [h, np.angle(np.vdot(shift(f[:n], h, 0, dw), r))]) for h in (-8, 0, 8)), key=lambda q: q.cost); out.append((*best.x, best.cost))
    return np.array(out)
def lor(x, a, c, w, ph, b0, b1):                             # complex Lorentzian, real part after phase
    l = a * (w/2) / ((w/2) + 1j * (x - c)); return (l * np.exp(1j * ph)).real + b0 + b1 * (x - c)
def lsq(f, p0, x, y, lo=None, hi=None): return least_squares(lambda p: f(x, *p) - y, p0, x_scale=np.maximum(np.abs(p0), 1e-3), bounds=(lo if lo is not None else -np.inf, hi if hi is not None else np.inf), max_nfev=4000)

def analyse(met, ref, h, keep=None):
    dw, f0 = 2 * h['dwell'], h['f0']; nt = met.shape[1]; keep = np.arange(nt) if keep is None else keep; p = ax(dw, f0); A = met[:, keep]
    w = ref.mean((0, 1)); W = spec(w, dw, 0); ph0 = -np.angle(w[:5].mean()); Wr = (W * np.exp(1j * ph0)).real; warea = np.trapezoid(Wr[(p > 4.2) & (p < 5.2)], p[(p > 4.2) & (p < 5.2)]); warea = abs(warea)
    al = []
    for e in (0, 1): m = np.median(A[e].real, 0) + 1j * np.median(A[e].imag, 0); q = align(A[e], m, dw); al.append(np.stack([shift(f, a, b, dw) for f, (a, b, _) in zip(A[e], q)])); (qs := q) if e == 0 else None
    cost = np.array([np.sum(np.abs(a[:, :200] - a.mean(0)[:200])**2, 1) for a in al]); z = (cost - np.median(cost, 1, keepdims=True)) / (1.4826 * np.median(np.abs(cost - np.median(cost, 1, keepdims=True)), 1, keepdims=True)); ok = (z < 4).all(0)
    S = [spec(a[ok].mean(0), dw) * np.exp(1j * ph0) for a in al]
    naa = [np.abs(s[(p > 1.9) & (p < 2.1)]).max() for s in S]; on, off = (S[0], S[1]) if naa[0] < naa[1] else (S[1], S[0])                       # editing at 1.9 ppm saturates NAA in ON
    def cplx(lo, hi):                                        # complex Lorentzian + complex linear baseline
        m = (p > lo) & (p < hi); y = off[m]; x = p[m]; i = np.abs(y - y[[0, -1]].mean()).argmax(); f = lambda q: q[0] * (q[2]/2) / ((q[2]/2) + 1j * (x - q[1])) * np.exp(1j * q[3]) + q[4] + 1j * q[5] + (q[6] + 1j * q[7]) * (x - q[1])
        r = min((least_squares(lambda q: (lambda d: np.r_[d.real, d.imag])(f(q) - y), [np.abs(y).max(), x[i], .05, t0, 0, 0, 0, 0], x_scale=[np.abs(y).max(), .01, .01, 1, np.abs(y).max(), np.abs(y).max(), np.abs(y).max(), np.abs(y).max()]) for t0 in (-2, 0, 2)), key=lambda q: q.cost).x
        if r[2] < 0: r[2] = -r[2]; r[0] = -r[0]; r[3] = -r[3]                     # not reached for a well-posed peak; kept explicit
        if r[0] < 0: r[0] = -r[0]; r[3] += np.pi
        return r
    qc, qn = cplx(2.93, 3.12), cplx(1.93, 2.12); a, c, wd, ph = qc[:4]; slope = np.angle(np.exp(1j * (qc[3] - qn[3]))) / (qc[1] - qn[1])      # rad per ppm: acquisition delay
    a, wd = abs(a), abs(wd)
    crarea = np.pi / 2 * a * abs(wd); lw = abs(wd) * f0 - 3; p2 = p - c + 3.02; cor = np.exp(-1j * (ph + slope * (p - c))); on, off = on * cor, off * cor
    # residual ON/OFF misalignment: minimise the choline/creatine subtraction artefact
    fo = np.arange(-6, 6.1, .5); t = lambda s, hz: np.interp(p2 + hz / f0, p2[::1 if p2[1] > p2[0] else -1], s.real[::1 if p2[1] > p2[0] else -1]); mm = (p2 > 3.15) & (p2 < 3.27); hz = fo[np.argmin([np.std((t(on, q) - off.real)[mm]) for q in fo])]; D = t(on, hz) - off.real
    g = (p2 > 2.79) & (p2 < 4.1); x, y = p2[g], D[g]; sc = np.abs(y).max(); y = y / sc; wt = np.where((x > 3.15) & (x < 3.28), .1, 1.)
    def mod(x, a, c, s, g1, gc, gs, g2, b0, b1, b2, b3): u = x - 3.4; return a * np.exp(-(x-c)**2/2/s**2) + g1 * np.exp(-(x-gc-.03)**2/2/gs**2) + g2 * np.exp(-(x-gc+.03)**2/2/gs**2) + b0 + b1*u + b2*u*u + b3*u**3
    p0 = [.5, 3.02, .08, .5, 3.75, .03, .5, 0, 0, 0, 0]; lo = [0, 2.92, .03, 0, 3.65, .01, 0, -2, -5, -9, -20]; hi = [5, 3.12, .14, 5, 3.85, .08, 5, 2, 5, 9, 20]
    q = least_squares(lambda v: (mod(x, *v) - y) * wt, p0, bounds=(lo, hi)); v = q.x.copy(); res = np.std(((mod(x, *v) - y))[(x < 3.15) | ((x > 3.28) & (x < 3.55))]); rg = np.std((mod(x, *v) - y)[(x > 3.55) & (x < 3.95)])
    # GABA+ on its own standard window (2.79-3.55 ppm): Gaussian + quadratic baseline, choline residue down-weighted
    gg = (p2 > 2.79) & (p2 < 3.55); xg, yg = p2[gg], D[gg] / sc; wg = np.where((xg > 3.15) & (xg < 3.28), .1, 1.); G = lambda x, a, c, s, b0, b1, b2: a * np.exp(-(x-c)**2/2/s**2) + b0 + b1*(x-3.1) + b2*(x-3.1)**2
    qg = least_squares(lambda u: (G(xg, *u) - yg) * wg, [.5, 3.02, .06, 0, 0, 0], bounds=([0, 2.92, .03, -2, -5, -20], [5, 3.12, .14, 2, 5, 20])).x; res = np.std((G(xg, *qg) - yg)[wg == 1]); v[0], v[1], v[2] = qg[:3]
    ga, gx = v[0] * v[2] * np.sqrt(2*np.pi) * sc, (v[3] + v[6]) * v[5] * np.sqrt(2*np.pi) * sc
    return dict(gaba_cr=ga / crarea, glx_cr=gx / crarea, gaba_w=ga / warea * 1e4, glx_w=gx / warea * 1e4, gaba_fiterr=100 * res / v[0] if v[0] > 0 else 999., glx_fiterr=100 * rg / max(v[3], v[6], 1e-9), cr_lw_hz=float(lw), n_used=int(ok.sum()), n=int(len(keep)), delay_ms=float(slope / (2 * np.pi * f0) * 1e3), drift_hz=float(np.ptp(qs[:, 0])), gaba_ppm=v[1]), (p2, D / crarea, off.real / crarea, np.r_[xg, x[x > 3.55]], np.r_[G(xg, *qg), mod(x, *q.x)[x > 3.55]] * sc / crarea)

def fitone(f):
    z = np.load(f); h = json.loads(str(z['hdr'])); k = int(z['k0']); met, ref = z['met'][:, :, k:], z['ref'][:, :, k:]; Q = ('gaba_cr', 'glx_cr', 'gaba_w', 'glx_w')
    try:
        r, cv = analyse(met, ref, h); a, _ = analyse(met, ref, h, np.arange(0, met.shape[1], 2)); b, _ = analyse(met, ref, h, np.arange(1, met.shape[1], 2)); keep = (cv[0] > .5) & (cv[0] < 4.4)
        np.savez(OUT / f'{f.stem}_fit', p=cv[0][keep], D=cv[1][keep], off=cv[2][keep], x=cv[3], m=cv[4]); return dict(sub=f.stem) | r | {f'odd_{q}': a[q] for q in Q} | {f'even_{q}': b[q] for q in Q}
    except Exception as e: return dict(sub=f.stem, error=f'{type(e).__name__}: {e}')
def fitall():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as ex: D = pd.DataFrame(ex.map(fitone, sorted(OUT.glob('sub-?????.npz'))))
    D.to_csv(PRIV / 'mrs_fits.csv', index=False); print(D.describe().T[['count', 'mean', 'std', 'min', 'max']].round(3).to_string()); 'error' in D and print(D[['sub', 'error']].dropna().values.tolist())
if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == 'fit': fitall()
    else:
        R = w0_retrieve(); tab = R.table(); e = pd.read_csv(REL / 'W1_eligibility.csv'); subs = sys.argv[3:] or list(e[e.status == 'eligible'].participant_id)
        def safe(s):
            try: return one(s, R, tab)
            except Exception as x: return f'{s} FAILED {type(x).__name__}: {x}'
        with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3) as ex:
            for m in ex.map(safe, subs): print(m, flush=True)
