"""Induced visual gamma: trial QC -> LCMV virtual sensor in the anatomical visual ROI -> baseline-relative spectrum -> bootstrap peak.
Reads only MEG, co-registration and anatomical labels. Never opens a diffusion, qMT or spectroscopy value.
usage: s03_gamma.py k n [sub ...]"""
import json, sys, zlib
import numpy as np, pandas as pd, mne
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import hann
from w1 import *
mne.set_log_level('ERROR')
F = np.arange(0, FS/2 + .1, 0.5); BAND = (F >= 30) & (F <= 90); NF = int(FS / 0.5); SEG = int(0.5 * FS); NB = 1000
OUT = PRIV / 'gamma'

def t2i(t): return int(round((t - T0) * FS))
def bp(x, lo, hi): return sosfiltfilt(butter(4, [lo, hi], 'bandpass', fs=FS, output='sos'), x, axis=-1)
def rz(x): m = np.median(x); return (x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-30)
def delines(X):                                              # remove phase-stable 50 Hz (and harmonic) by least squares over each whole epoch
    t = np.arange(X.shape[-1]) / FS; B = np.stack([f(2*np.pi*h*t) for h in (50, 100) for f in (np.sin, np.cos)]); return X - (X @ np.linalg.pinv(B)) @ B

def qc(z):
    X, E, H = z['X'].astype('f8'), z['E'].astype('f8'), z['H'].astype('f8'); tr = z['trials'][z['kept']]; acc = (tr[:, 1] - tr[:, 0]) / z['sfreq']; off = (tr[:, 2] - tr[:, 0]) / z['sfreq']
    ok = (tr[:, 1] > 0) & (tr[:, 2] > 0) & (acc > .7) & (acc < 3.1); n = len(X); end = np.where(ok, acc, 1.0); r = {}
    a, w = t2i(-1.3), np.array([t2i(e) for e in end])
    hf = np.log(np.stack([bp(x, 105, 140)[:, a:b].var(1) for x, b in zip(X, w)])); lvl = np.log(np.stack([bp(x, 2, 140)[:, a:b].var(1) for x, b in zip(X, w)]))
    bad = np.abs(rz(np.median(lvl, 0) - np.median(lvl))) > 6; g = ~bad                                       # channels
    r['muscle'] = rz(np.sort(hf[:, g], 1)[:, -30:].mean(1)) > 4
    r['jump'] = np.array([np.abs(np.diff(x[g][:, a:b], axis=1)).max() for x, b in zip(X, w)]); r['jump'] = rz(np.log(r['jump'])) > 5
    eo = bp(E[:, :2], 1, 15) if E.shape[1] >= 2 else np.zeros((n, 1, X.shape[2])); pp = np.stack([np.ptp(e[:, a:b], axis=1) for e, b in zip(eo, w)])
    thr = np.maximum(3 * np.median(pp, 0), 1.5e-4); r['eog'] = (pp > thr).any(1)                             # blinks / large saccades
    P = H.reshape(n, 3, 3, -1); med = np.median(P, (0, 3), keepdims=True); valid = np.abs(H).max() > 1e-4
    dv = np.linalg.norm(P - med, axis=2).max(1) * 1000 if valid else np.zeros((n, H.shape[-1])); r['move'] = dv.max(1) > 5
    r['incomplete'] = ~ok; rej = np.any(list(r.values()), 0)
    info = {f'rej_{k}': int(v.sum()) for k, v in r.items()} | dict(n_trials=n, n_good=int((~rej).sum()), bad_channels=int(bad.sum()), head_move_mm=float(np.median(dv)), head_move_p95_mm=float(np.percentile(dv, 95)), hlc_valid=bool(valid), eog_pp=[float(v) for v in np.median(pp, 0)], n_long=int((ok & ~rej & (acc >= .8)).sum()))
    return X, acc, ~rej, g, info

def forward(sub, js):
    info = mne.io.read_info(RED / f'{sub}-info.fif'); c = np.load(REG / f'{sub}.npz'); T = np.array(js['ctf_head_to_head'])
    ap = lambda x: x @ T[:3, :3].T + T[:3, 3]; m = np.isin(c['name'], VIS); p = c['pts'][m]; nm, hm = c['name'][m], c['hemi'][m]
    key = np.round(p / 5).astype(int); _, i = np.unique(key, axis=0, return_index=True); pos = p[i]          # ~5 mm grid of visual cortex voxels
    surf = dict(rr=ap(c['verts'] / 1000), tris=c['tris'], coord_frame=mne.io.constants.FIFF.FIFFV_COORD_HEAD)
    d = mne.surface.complete_surface_info(dict(rr=surf['rr'].copy(), tris=c['tris'].astype(np.int32)), copy=False)
    d.update(id=mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN, sigma=0.3, coord_frame=mne.io.constants.FIFF.FIFFV_COORD_MRI)   # head axes used as "MRI" axes
    bem = mne.make_bem_solution([mne.bem.ConductorModel(d) if False else d])
    rr = ap(pos / 1000); nn = np.tile([0, 0, 1.], (len(rr), 1)); src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=nn))
    fwd = mne.make_forward_solution(info, mne.Transform('head', 'mri', np.eye(4)), src, bem, meg=True, eeg=False, mindist=0.)
    use = fwd['src'][0]['vertno']; mag = [info['ch_names'][k] for k in mne.pick_types(info, meg='mag', ref_meg=False, exclude=[])]
    assert [n for n in fwd['sol']['row_names']] == mag, 'channel order'
    return fwd['sol']['data'].reshape(len(mag), len(use), 3), pos[use], nm[i][use], hm[i][use], rr[use]

def weights(X, idx, acc, g, G):
    """Scalar LCMV, 30-90 Hz, common covariance of baseline and steady stimulation, 5% loading, unit-noise-gain, max-power orientation."""
    Cb = np.zeros((g.sum(),)*2); Cs = Cb.copy(); nb = ns = 0; a0, a1, s0 = t2i(-1.3), t2i(-.2), t2i(.3)
    for k in idx:
        y = XB[k][g]; b = y[:, a0:a1]; s = y[:, s0:t2i(acc[k])]; Cb += b @ b.T; nb += b.shape[1]; Cs += s @ s.T; ns += s.shape[1]
    Cb /= nb; Cs /= ns; C = (Cb + Cs) / 2; Ci = np.linalg.inv(C + .05 * np.trace(C) / len(C) * np.eye(len(C))); W, pc = [], []
    for j in range(G.shape[1]):
        L = G[g, j]; u, s, vt = np.linalg.svd(L, full_matrices=False); L2 = L @ vt[:2].T                       # drop the near-silent orientation
        A = L2.T @ Ci @ L2; B = L2.T @ Ci @ Ci @ L2; ev, V = np.linalg.eig(np.linalg.solve(B, A)); o = V[:, ev.real.argmax()].real
        w = Ci @ (L2 @ o); w /= np.linalg.norm(w); W.append(w); pc.append(100 * (np.sqrt((w @ Cs @ w) / (w @ Cb @ w)) - 1))
    return np.array(W), np.array(pc)

HW = hann(SEG, sym=False)
def segspec(y, starts):
    if not len(starts): return np.zeros(len(F)), 0
    s = np.stack([y[k:k+SEG] for k in starts]); s = (s - s.mean(1, keepdims=True)) * HW; return (np.abs(np.fft.rfft(s, NF, axis=1))**2).sum(0), len(starts)
def trialspec(y, acc):
    st = [k for k in range(t2i(.3), t2i(acc) - SEG + 1, SEG // 2)]; ba = [k for k in range(t2i(-1.3), t2i(-.2) - SEG + 1, SEG // 2)]
    return segspec(y, st), segspec(y, ba)
def pct(Ps, ns, Pb, nb): return 100 * (np.sqrt((Ps.sum(0) / ns.sum()) / (Pb.sum(0) / nb.sum())) - 1)

def peakfit(Ps, ns, Pb, nb, rng, nboot=NB, full=True):
    s = pct(Ps, ns, Pb, nb); n = len(Ps); fb = F[BAND]; I = rng.integers(0, n, (nboot, n)); cnt = np.stack([np.bincount(i, minlength=n) for i in I]).astype(float)
    B = 100 * (np.sqrt((cnt @ Ps / (cnt @ ns)[:, None]) / (cnt @ Pb / (cnt @ nb)[:, None])) - 1); Bb = B[:, BAND]; pk = fb[Bb.argmax(1)]; r = dict(pgf=float(np.median(pk)), pgf_mean=float(pk.mean()), pgf_sd=float(pk.std()))
    h = np.array([np.sum(np.abs(pk - f) <= 2) for f in fb]); mode = fb[h.argmax()]; r |= dict(mode=float(mode), conc=float(h.max() / nboot), other=float(np.mean(np.abs(pk - mode) > 8)))
    c = (F >= 30) & (F <= 80); w = np.clip(s[c], 0, None); r |= dict(argmax=float(fb[s[BAND].argmax()]), height=float(s[BAND].max()), cog=float((w * F[c]).sum() / max(w.sum(), 1e-9)), amp_mean=float(s[c].mean()))
    r['height_lo'] = float(np.percentile(B[:, np.abs(F - r['pgf']).argmin()], 2.5))
    if full:                                                  # detection: random swap of stimulus and baseline within trials, max over 30-90 Hz
        ms, mb = Ps / np.maximum(ns, 1)[:, None], Pb / np.maximum(nb, 1)[:, None]; k = ns > 0; ms, mb = ms[k], mb[k]; q = lambda S: (100 * (np.sqrt(((S @ ms) + ((1 - S) @ mb)) / (((1 - S) @ ms) + (S @ mb))) - 1))[:, BAND].max(1)
        sg = rng.integers(0, 2, (2000, len(ms))).astype(float); r['p_detect'] = float((1 + (q(sg) >= q(np.ones((1, len(ms))))[0]).sum()) / 2001)
        # secondary local maximum
        sm = s[BAND]; loc = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i-1] and sm[i] > sm[i+1]]; top = sm.argmax(); r['second'] = 0.
        for i in loc:
            if abs(fb[i] - fb[top]) >= 10: dip = sm[min(i, top):max(i, top)+1].min(); r['second'] = max(r['second'], float((sm[i] - dip) / max(sm[top], 1e-9)) if sm[i] > .7 * sm[top] else 0.)
    return r, s, np.percentile(B, [2.5, 97.5], axis=0)

def classify(r, n):
    if n < 30: return 'insufficient_trials'
    if r['p_detect'] >= .01 or r['height_lo'] <= 0: return 'absent'
    if r['pgf'] < 32 or r['pgf'] > 88: return 'edge'
    if r['other'] >= .2 or r['second'] >= .25: return 'multiple'
    if r['conc'] < .5: return 'ambiguous'
    return 'clear'

def run(sub):
    global XB
    z = np.load(RED / f'{sub}.npz'); js = json.load(open(RED / f'{sub}.json')); rng = np.random.default_rng(zlib.crc32(sub.encode()))
    X, acc, good, g, info = qc(z); X = delines(X - X.mean(-1, keepdims=True)); G, pos, nm, hm, rr = forward(sub, js); XB = np.stack([bp(x, 30, 90) for x in X]).astype('f4')
    long = acc >= .8; idx = np.where(good)[0]; use = np.where(good & long)[0]; res = dict(sub=sub) | info
    def pipeline(ix, boots=NB, full=True):
        w, pc = weights(XB, ix, acc, g, G); j = pc.argmax(); y = np.einsum('c,ncs->ns', w[j], X[:, g]); tr = [k for k in ix if long[k]]
        q = [trialspec(y[k], acc[k]) for k in tr]; Ps = np.array([a[0] for a, b in q]); ns = np.array([a[1] for a, b in q], float); Pb = np.array([b[0] for a, b in q]); nb = np.array([b[1] for a, b in q], float)
        return peakfit(Ps, ns, Pb, nb, rng, boots, full), pc, j, y
    (r, s, ci), pc, j, y = pipeline(idx); r['class'] = classify(r, len(use)); res |= r
    res |= dict(vs_label=str(nm[j]), vs_hemi=int(hm[j]), vs_ctf_mm=[float(v) for v in pos[j]], vs_pct=float(pc[j]), n_grid=len(pc)); halves = {}
    sets = dict(odd=idx[0::2], even=idx[1::2], first=idx[:len(idx)//2], second=idx[len(idx)//2:])
    for k, ix in sets.items(): (h, hs, _), hp, hj, _ = pipeline(ix, 500, False); res |= {f'{k}_{a}': h[a] for a in ('pgf', 'argmax', 'height', 'conc', 'cog', 'amp_mean')} | {f'{k}_vsdist': float(np.linalg.norm(pos[hj] - pos[j]))}; halves[k] = hs
    # published fixed window (0.3-1.4 s; includes the speed change on short trials) as a sensitivity estimate
    q = [(segspec(y[k], range(t2i(.3), t2i(1.4) - SEG + 1, SEG // 2)), segspec(y[k], range(t2i(-1.3), t2i(-.2) - SEG + 1, SEG // 2))) for k in idx]
    f, _, _ = peakfit(np.array([a[0] for a, b in q]), np.array([a[1] for a, b in q], float), np.array([b[0] for a, b in q]), np.array([b[1] for a, b in q], float), rng, 500, False); res |= dict(pgf_fixedwin=f['pgf'], cog_fixedwin=f['cog'], amp_fixedwin=f['amp_mean'])
    # frequency-resolved time course for the QC figure
    ff = np.arange(20, 100, 2.); tf = np.stack([np.mean([np.abs(np.fft.rfft((y[i, k:k+SEG] - y[i, k:k+SEG].mean()) * HW, NF))[(2*ff).astype(int)]**2 for i in use], 0) for k in range(0, y.shape[1] - SEG, 15)], 1)
    np.savez(OUT / f'{sub}.npz', F=F, s=s, ci=ci, tf=tf, tf_f=ff, tf_t=T0 + (np.arange(tf.shape[1]) * 15 + SEG / 2) / FS, pos=pos, pc=pc, name=nm, hemi=hm, **{f'h_{k}': v for k, v in halves.items()}); json.dump(res, open(OUT / f'{sub}.json', 'w'))
    return f"{sub} {res['class']} pgf {res['pgf']:.1f} sd {res['pgf_sd']:.1f} conc {res['conc']:.2f} h {res['height']:.0f}% p {res['p_detect']:.4f} other {res['other']:.2f} 2nd {res['second']:.2f} odd/even {res['odd_pgf']:.1f}/{res['even_pgf']:.1f} good {res['n_good']}/{res['n_trials']} " + ' '.join(f'{k[4:]}{v}' for k, v in res.items() if k.startswith('rej_')) + f" move {res['head_move_p95_mm']:.1f} {res['vs_label']}{res['vs_hemi']} cog {res['cog']:.1f} eog {res['eog_pp']} badch {res['bad_channels']}"

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True); k, n = int(sys.argv[1]), int(sys.argv[2]); subs = sys.argv[3:] or sorted(p.stem for p in RED.glob('sub-?????.npz'))[k::n]
    for s in subs:
        if not sys.argv[3:] and (OUT / f'{s}.json').exists() or not (REG / f'{s}.npz').exists(): continue
        try: print(run(s), flush=True)
        except Exception as x: import traceback; print(s, 'FAILED', type(x).__name__, x, flush=True); sys.argv[3:] and traceback.print_exc()
