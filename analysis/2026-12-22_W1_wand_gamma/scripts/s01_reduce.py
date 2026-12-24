"""Stream one visual-gamma recording at a time: verified download -> reduced epochs -> delete OUR raw copy.
usage: s01_reduce.py [n_download_threads] [sub ...]
Keeps per trial: 3rd-order-gradient MEG at 300 Hz (-1.6..3.2 s), EOG/EMG, head-coil positions, trigger times of onset(1)/speed-up(2)/offset(3)."""
import json, os, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, mne
from scipy.signal import resample_poly
from mne._fiff.compensator import make_compensator
from w1 import *
mne.set_log_level('ERROR'); R = w0_retrieve(); gate = threading.Semaphore(2)

def reader(raw, ds):
    """Memory-mapped .meg4 reader (MNE loads the whole 1 GB file). Header 8 bytes, then big-endian int32 [trial, channel, sample]."""
    f = [x for x in Path(ds).glob('*.meg4')]; assert len(f) == 1; nc = len(raw.ch_names); ex = raw._raw_extras[0]; ns = int(ex['block_size']); m = np.memmap(f[0], '>i4', 'r', offset=8); nt = m.size // (nc * ns)
    assert nt * nc * ns == m.size and nt * ns >= raw.n_times, (m.size, nc, ns, raw.n_times); m = m.reshape(nt, nc, ns); cal = raw._cals.copy()
    def get(lo, hi, ch=slice(None)):
        out = []
        while lo < hi: t, o = divmod(lo, ns); e = min(ns, o + hi - lo); out.append(np.asarray(m[t, ch, o:e], 'f8')); lo += e - o
        return np.concatenate(out, 1) * cal[ch][:, None]
    return get

def reduce(sub, ds, out):
    raw = mne.io.read_raw_ctf(ds, preload=False, system_clock='ignore'); sf = raw.info['sfreq']; q = int(round(sf / FS)); assert sf == 1200 and q == 4
    grade = raw.compensation_grade; get = reader(raw, ds)
    trig = np.round(get(0, raw.n_times, [raw.ch_names.index('UPPT001')])[0]).astype(int); on = np.where((np.diff(trig) != 0) & (trig[1:] != 0))[0] + 1; code = trig[on]
    trials = []
    for k in np.where(code == 1)[0]:                       # onset must be followed by 2 then 3 to count as complete
        a = on[k+1] if k+1 < len(on) and code[k+1] == 2 else -1; o = on[k+2] if a > 0 and k+2 < len(on) and code[k+2] == 3 else -1
        trials.append((on[k], a, o))
    trials = np.array(trials); mags = mne.pick_types(raw.info, meg='mag', ref_meg=False, exclude=[]); names = raw.ch_names
    eog = [n for n in ('hEOG', 'vEOG', 'EMG') if n in names]
    CM = np.eye(len(names)) if grade == 3 else make_compensator(raw.info, grade, 3)
    hlc = [n for c in '123' for a in '123' for n in names if n.startswith(f'HLC00{c}{a}')]; pad = 240; X, E, H, keep = [], [], [], []
    for i, (s, a, o) in enumerate(trials):
        lo, hi = s + int(T0*sf) - pad, s + int(T1*sf) + pad
        if lo < 0 or hi > raw.n_times: continue
        d = get(lo, hi); d0 = CM[mags] @ d; d0 = d0 - d0.mean(1, keepdims=True)
        X.append(resample_poly(d0, 1, q, axis=1)[:, pad//q:-pad//q].astype('f4'))
        e = d[[names.index(n) for n in eog]]; E.append(resample_poly(e - e.mean(1, keepdims=True), 1, q, axis=1)[:, pad//q:-pad//q].astype('f4'))
        H.append(d[[names.index(n) for n in hlc]][:, pad:-pad:120].astype('f4')); keep.append(i)
    np.savez(out.with_suffix('.tmp.npz'), X=np.stack(X), E=np.stack(E), H=np.stack(H), kept=np.array(keep), trials=trials, sfreq=sf, eog=eog, hlc=hlc, grade=grade, trig_s=on, trig_c=code)
    both = np.r_[mags, mne.pick_types(raw.info, meg=False, ref_meg=True)]   # reference sensors are needed to model 3rd-order gradients
    mne.io.write_info(str(out.with_name(sub + '-info.fif')), _g3(mne.pick_info(raw.info, np.sort(both)), grade), overwrite=True)
    ct = raw.info['ctf_head_t']['trans']; json.dump(dict(sub=sub, n_trials=len(trials), n_kept=len(keep), grade=int(grade), ctf_head_to_head=ct.tolist(), codes={int(c): int((code == c).sum()) for c in np.unique(code)}), open(out.with_suffix('.json'), 'w'))
    os.replace(out.with_suffix('.tmp.npz'), out)

def _g3(info, grade):                                        # mark the stored sensor definition as 3rd-order gradiometer data
    if grade != 3:
        from mne._fiff.compensator import set_current_comp; set_current_comp(info, 3)
    return info

def one(sub):
    out = RED / f'{sub}.npz'
    if out.exists(): return f'{sub} cached'
    if shutil.disk_usage(ROOT).free < 40e9: return f'{sub} SKIPPED low disk'
    t = time.time(); rel = f'{sub}/ses-01/meg/{sub}_ses-01_task-visual.ds/'; tab = R.table()
    for p in [p for p in tab.index if p.startswith(rel) and '/hz.ds/' not in p and tab.at[p, 'bytes'] > 0] + [f'{sub}/ses-01/meg/{sub}_ses-01_headshape.pos']:
        if p in tab.index: R.fetch(p, tab)
    td = time.time() - t
    with gate: reduce(sub, str(R.DL / rel), out)
    meg = [f for f in (R.DL / rel).iterdir() if f.suffix == '.meg4' or f.name.split('.')[-1].endswith('_meg4')]
    for f in meg: f.unlink()                                # only the copy this script downloaded; re-fetchable by checksum
    return f'{sub} ok download {td:.0f}s total {time.time()-t:.0f}s'

if __name__ == '__main__':
    RED.mkdir(parents=True, exist_ok=True); n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    e = pd.read_csv(REL / 'W1_eligibility.csv'); order = {'eligible': 0, 'eligible_no_demographics': 1, 'reduced_correction_sensitivity_only': 2}
    subs = sys.argv[2:] or [s for s in e[e.status.isin(order)].assign(o=lambda d: d.status.map(order)).sort_values(['o', 'participant_id']).participant_id]
    def safe(s):
        try: return one(s)
        except Exception as x: return f'{s} FAILED {type(x).__name__}: {x}'
    with ThreadPoolExecutor(n) as ex:
        for m in ex.map(safe, subs): print(m, flush=True)
