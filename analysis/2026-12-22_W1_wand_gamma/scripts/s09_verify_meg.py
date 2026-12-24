"""Independent re-estimate of the peak with MNE's LCMV + multitaper (no beamformer or spectral code shared with s03; trial QC and geometry are shared).
usage: s09_verify_meg.py n_subjects"""
import json, sys, zlib, numpy as np, pandas as pd, mne
from mne.beamformer import make_lcmv, apply_lcmv_epochs
from mne.time_frequency import psd_array_multitaper
from w1 import *
import s03_gamma as G
mne.set_log_level('ERROR')
def one(sub):
    z = np.load(RED / f'{sub}.npz'); js = json.load(open(RED / f'{sub}.json')); X, acc, good, g, _ = G.qc(z); full = mne.io.read_info(RED / f'{sub}-info.fif'); T = np.array(js['ctf_head_to_head'])
    c = np.load(REG / f'{sub}.npz'); m = np.isin(c['name'], VIS); p = c['pts'][m]; _, i = np.unique(np.round(p / 6).astype(int), axis=0, return_index=True); ap = lambda x: x @ T[:3, :3].T + T[:3, 3]; rr = ap(p[i] / 1000)
    ctr = ap(c['verts'] / 1000); s0 = np.linalg.lstsq(np.c_[2 * ctr, np.ones(len(ctr))], (ctr**2).sum(1), rcond=None)[0][:3]          # sphere fitted to the brain surface instead of the single shell
    sph = mne.make_sphere_model(r0=s0, head_radius=None); src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=np.tile([0, 0, 1.], (len(rr), 1)))); fwd = mne.make_forward_solution(full, mne.Transform('head', 'mri', np.eye(4)), src, sph, eeg=False, mindist=0.)
    names = [full['ch_names'][k] for k in mne.pick_types(full, meg='mag', ref_meg=False, exclude=[])]; info = mne.create_info(names, FS, 'mag'); ix = np.where(good & (acc >= 1.3))[0]
    ep = mne.EpochsArray(X[ix], info, tmin=T0, verbose=False); keep = [n for n, k in zip(names, g) if k]; ep.pick(keep)
    ct = {ch['ch_name']: ch['coil_type'] for ch in full['chs']}
    for ch in ep.info['chs']: ch['coil_type'] = ct[ch['ch_name']]          # keep the 3rd-order-gradient flag so MNE can check data against forward model
    f = ep.copy().filter(30, 90, verbose=False); cov = mne.compute_covariance(f, tmin=-1.3, tmax=1.3); noise = mne.make_ad_hoc_cov(ep.info); fwd = mne.pick_channels_forward(fwd, keep, ordered=True)
    flt = make_lcmv(ep.info, fwd, cov, reg=.05, noise_cov=noise, pick_ori='max-power', weight_norm='unit-noise-gain', reduce_rank=True, rank=None)
    st = np.stack([s.data for s in apply_lcmv_epochs(ep, flt)]); a = (G.t2i(.3), G.t2i(1.3)); b = (G.t2i(-1.3), G.t2i(-.3)); q = np.stack([s.data for s in apply_lcmv_epochs(f, flt)]); v = (q[:, :, a[0]:a[1]].var((0, 2)) / q[:, :, b[0]:b[1]].var((0, 2))).argmax()
    P1, fr = psd_array_multitaper(st[:, v, a[0]:a[1]], FS, 30, 90, bandwidth=6); P0, _ = psd_array_multitaper(st[:, v, b[0]:b[1]], FS, 30, 90, bandwidth=6); r = np.sqrt(P1.mean(0) / P0.mean(0)) - 1; return float(fr[r.argmax()]), len(ix)
if __name__ == '__main__':
    R = {f.stem: json.load(open(f)) for f in (PRIV / 'gamma').glob('sub-*.json')}; ids = sorted(s for s in R if R[s]['class'] == 'clear'); rng = np.random.default_rng(20261223); rows = []
    for s in rng.permutation(ids)[:int(sys.argv[1])]:
        p, n = one(s); rows.append(dict(sub=s, main=R[s]['pgf'], independent=p, n=n)); print(s, R[s]['pgf'], p, n, flush=True)
    D = pd.DataFrame(rows); D.to_csv(PRIV / 'verify_meg.csv', index=False); d = D.independent - D.main; o = dict(n=len(D), r=float(np.corrcoef(D.main, D.independent)[0, 1]), mean_diff=float(d.mean()), median_abs_diff=float(d.abs().median()), max_abs_diff=float(d.abs().max())); (STUDY / 'tables/verify_meg.json').write_text(json.dumps(o)); print(o)
