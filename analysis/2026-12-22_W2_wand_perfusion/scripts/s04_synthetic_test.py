"""Code test and power on SYNTHETIC perfusion with the REAL predictor structure (W0 tables only; no perfusion file is read)."""
import sys, json, time; from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from w2stats import *
def preds():
    w = pd.read_csv(REL/'predictors_wide_gm70.csv'); a = pd.read_csv(REL/'participants.csv').set_index('participant_id'); e = pd.read_csv(REL/'W2_eligibility.csv'); ids = e[(e.status == 'eligible')&e.qmt_qc_pass].participant_id.tolist(); w['k'] = w.hemisphere+'_'+w.parcel; ref = pd.read_csv(C3/'derived/parcels_DKT.csv'); keys = (ref.hemi+'_'+ref.region).tolist()
    g = lambda c: w[w.parcel_qc == 'pass'].pivot(index='participant_id', columns='k', values=c).reindex(index=ids, columns=keys).to_numpy(float); X = {c: clip4(g(c)) for c in 'H sigma_rel MD FA MK thickness_label_mm csf_fraction gm_fraction iso_dist_mm BPF'.split()}; ok = np.isfinite(X['H']).mean(0) >= .9
    return {k: np.where(np.isfinite(v[:, ok]), v[:, ok], np.nanmean(v[:, ok], 0)) for k, v in X.items()}, ref[ok].reset_index(drop=True)
X, ref = preds() if __name__ != 'nope' else (None, None); n, p = X['H'].shape; mid = ref[['mid_x', 'mid_y', 'mid_z']].to_numpy(); m_ = mid.copy(); m_[ref.hemi == 'R', 0] *= -1; Dm = np.linalg.norm(m_[:, None]-m_[None], axis=2); same = (ref.hemi.to_numpy()[:, None] == ref.hemi.to_numpy()[None]); Lc = np.linalg.cholesky(np.exp(-Dm/25)*np.where(same, 1, .6)+1e-6*np.eye(p))
NU = ['sigma_rel', 'thickness_label_mm', 'gm_fraction', 'csf_fraction', 'iso_dist_mm']
def synth(seed, rho_i=0., rho_p=0.):
    r = np.random.default_rng(seed); eh = zc(additive(X['H'])[2]); nz = zc(additive(X['sigma_rel'])[2]); th = zc(additive(X['thickness_label_mm'])[2]); sm = r.normal(size=(n, p))@Lc.T; hp = additive(X['H'])[0]; hp = (hp-hp.mean())/hp.std(); return 4+.2*(rho_p*hp+np.sqrt(1-rho_p**2)*r.normal(size=n))[:, None]+.15*(Lc@r.normal(size=p))+.1*(rho_i*eh+np.sqrt(1-rho_i**2)*sm+.2*nz+.2*th)
def tB(a): s, rho = a; return idio(synth(s, rho), X['H'], [X[c] for c in NU], n_perm=500, n_boot=0, seed=s)[0]
def tC(a):
    s, rho = a; Y = synth(s, rho); base = [X[c] for c in ['MD', 'FA', 'MK', 'gm_fraction', 'csf_fraction', 'thickness_label_mm', 'BPF', 'sigma_rel', 'iso_dist_mm']]; AS = np.random.default_rng(s+7).normal(size=(n, 2)); return incremental(Y, base, X['H'], AS, None, reps=3, n_perm=39 if rho == 0 else 19, n_boot=50, seed=s, perm_reps=1)
if __name__ == '__main__':
    t = time.time(); print('people, parcels', n, p); o = {}
    with ProcessPoolExecutor(3) as ex:
        for rho in (0., .03, .05, .08): R = list(ex.map(tB, [(1000*int(rho*100)+k, rho) for k in range(400 if rho == 0 else 150)], chunksize=10)); o[f'B2_rho{rho}'] = dict(reject=float(np.mean([q['p'] < .05 for q in R])), mean_r=float(np.mean([q['r'] for q in R])), null_sd=float(np.mean([q['null_sd'] for q in R]))); print(rho, o[f'B2_rho{rho}'], round(time.time()-t), flush=True)
        for rho in (0., .1, .15): R = list(ex.map(tC, [(5000+k, rho) for k in range(60 if rho == 0 else 24)], chunksize=3)); o[f'C_rho{rho}'] = dict(reject=float(np.mean([q['p_idio'] <= .05 for q in R])), dR2_idio=float(np.mean([q['dR2_idio'] for q in R])), dR2_total=float(np.mean([q['dR2_total'] for q in R])), p_person_reject=float(np.mean([q['p_person'] <= .05 for q in R]))); print('C', rho, o[f'C_rho{rho}'], round(time.time()-t), flush=True)
    json.dump(o, open(TAB/'synthetic_test.json', 'w'), indent=1)
