"""Merge of perfusion with predictors, perfusion QC (blind) and person covariates."""
import json, re
import pandas as pd
from w2stats import *
def demographics():
    d = pd.read_csv(P0/'official/root_participants.tsv', sep='\t', dtype=str); d = d.apply(lambda c: c.str.strip().str.strip('"')); d.columns = [c.strip('"') for c in d.columns]; d = d.set_index('participant_id'); o = pd.DataFrame(index=d.index)
    for c in ('age', 'weight', 'height', 'bp_systolic', 'bp_diastolic', 'smoking'): o[c] = pd.to_numeric(d[c], errors='coerce')
    o['male'] = (d.sex == 'Male').astype(float).where(d.sex.isin(['Male', 'Female'])); o['bmi'] = o.weight/(o.height/100)**2; o['map'] = o.bp_diastolic+(o.bp_systolic-o.bp_diastolic)/3; return o
def qc_table():
    e = pd.read_csv(REL/'W2_eligibility.csv').set_index('participant_id'); R = []
    for s in e.index:
        f = OUT/s/'qc.json'
        if not f.exists(): R.append(dict(participant_id=s, processed=False)); continue
        q = json.load(open(f)); r = q.pop('reg'); q.update(align_shift_mm=r['shift_from_header_mm'], align_half_mm=r['half_disagreement_mm']); q['quadrant_min'] = min(q.pop('sign_consistency_quadrants')); ap = q.pop('ap_pa_corr'); q['appa_before'], q['appa_after'] = ap['none'], ap['minus']; h, m, sec = q['time'].split(':'); q['hour'] = int(h)+int(m)/60; q.pop('zigzag_mm_deg'); R.append(dict(q, processed=True))
    d = pd.DataFrame(R).set_index('participant_id'); T = {'series': d.series.eq('mag_PCASL_1.8_PLD_2.0_5MM_VE11c'), 'volumes': d.n_vol.eq(110), 'tag_sign': d.tag_first_sign_consistency.ge(.9)&d.quadrant_min.ge(.8), 'motion': d.fd_mean.le(.5), 'pairs': d.n_pairs_kept.ge(40), 'perf_gm': d.perf_gm_corr.ge(.4), 'align_half': d.align_half_mm.le(2), 't1_t1': d.t1_t1_corr.ge(.8), 'coverage': d.cortex_coverage.ge(.9), 'gm_cbf': d.gm_cbf_raw50.between(20, 100), 'gm_wm': d.gm_wm_ratio.ge(1.5)}
    d['fail'] = [';'.join(k for k in T if not T[k][s]) for s in d.index]; d['pass'] = d.fail.eq('')&d.processed.eq(True); return d.join(e.rename(columns={'status': 'w0_status'}))
WCOL = 'H H_b0w H_rc H_rc_b0w H_pvc H_rc_sigma90 H_rc_sigma110 sigma_rel MD FA MK high_b_curvature S_2400 S_6000 S_2400_rc S_6000_rc BPF R1 thickness_label_mm curvature_label gm_fraction csf_fraction iso_dist_mm b0_cv H_unstable_shift'.split()
class Data:
    """parc: DKT | DKT_LR (left-right mean) | SCH. cohort: list of ids (default: main cohort)."""
    def __init__(s, status='eligible', parc='DKT', ids=None, qmt=False):
        q = qc_table(); g = q[q['pass']&(q.w0_status == status)]; g = g[g.qmt_qc_pass == True] if qmt else g; s.ids = [i for i in g.index if ids is None or i in ids]; s.q = q.loc[s.ids]; s.demo = demographics().reindex(s.ids); ph = pd.read_csv(P2/'physio.csv').set_index('participant_id').reindex(s.ids); s.phys = ph; s.X = {}
        if parc == 'SCH':
            d = pd.concat([pd.read_csv(P2/'schaefer'/f'{i}.csv') for i in s.ids]); keys = list(range(1, 201)); pv = lambda c: d.pivot(index='participant_id', columns='parcel', values=c).reindex(index=s.ids, columns=keys).to_numpy(float)
            good = (pv('coverage') >= .8)&(pv('neff_pvc') >= 5)&(pv('cbf_pvc') > 0)&(pv('n_dwi') >= 10); cols = 'cbf_pvc cbf_raw50 asl_gm asl_csf H H_b0w MD FA MK dwi_csf sigma_rel iso_dist_mm BPF'.split(); A = {c: np.where(good, pv(c), np.nan) for c in cols}; A['csf_fraction'] = A.pop('dwi_csf'); cen = np.stack([np.nanmean(pv(c), 0) for c in ('cx', 'cy', 'cz')], 1); s.keys = np.array([f'S{k}' for k in keys]); s.hemi = np.array(['L']*100+['R']*100); s.lobe = None; s.mid = cen; s.sph = None
        else:
            d = pd.concat([pd.read_csv(OUT/i/'parcels_dkt.csv') for i in s.ids]); d['k'] = d.hemisphere+'_'+d.parcel; w = pd.read_csv(REL/'predictors_wide_gm70.csv'); src = 'predictors'
            if status.startswith('reduced'): L = pd.read_parquet(REL/'measurements_long.parquet'); L = L[L.participant_id.isin(s.ids)&(L.gm_threshold.isin([.7])|L.gm_threshold.isna())].copy(); L[['source', 'participant_id', 'hemisphere', 'parcel', 'measurement']] = L[['source', 'participant_id', 'hemisphere', 'parcel', 'measurement']].astype(str); L = L[~L.source.str.contains('official')]; w = L.pivot_table(index=['participant_id', 'hemisphere', 'parcel'], columns='measurement', values='value', aggfunc='first').reset_index(); w['parcel_qc'] = 'pass'
            w['k'] = w.hemisphere+'_'+w.parcel; s.ref = pd.read_csv(C3/'derived/parcels_DKT.csv'); keys = (s.ref.hemi+'_'+s.ref.region).tolist(); pv = lambda t, c: t.pivot(index='participant_id', columns='k', values=c).reindex(index=s.ids, columns=keys).to_numpy(float); w['ok'] = (w.parcel_qc == 'pass').astype(float); good = (pv(d, 'coverage') >= .8)&(pv(d, 'neff_pvc') >= 5)&(pv(d, 'cbf_pvc') > 0)&(pv(w, 'ok') == 1); A = {c: np.where(good, pv(d, c), np.nan) for c in d.columns if c not in ('participant_id', 'hemisphere', 'parcel', 'k')}; A.update({c: np.where(good, pv(w, c), np.nan) for c in WCOL if c in w})
            s.keys = np.array(keys); s.hemi = s.ref.hemi.to_numpy(); s.lobe = s.ref.lobe.to_numpy(); s.mid = s.ref[['mid_x', 'mid_y', 'mid_z']].to_numpy(); s.sph = s.ref[['sph_x', 'sph_y', 'sph_z']].to_numpy()
        kp = np.isfinite(A['cbf_pvc']).mean(0) >= .9; s.dropped = s.keys[~kp].tolist(); s.valid_frac = float(np.isfinite(A['cbf_pvc'][:, kp]).mean())
        with np.errstate(all='ignore'): s.X = {c: (np.log(np.where(v > 0, v, np.nan)) if c.startswith('cbf') else v if c.startswith(('se_', 'neff')) else clip4(v))[:, kp] for c, v in A.items()}
        for a in ('keys', 'hemi', 'mid'): setattr(s, a, getattr(s, a)[kp])
        if s.lobe is not None: s.lobe = s.lobe[kp]; s.sph = s.sph[kp]; s.ref = s.ref[kp].reset_index(drop=True)
        if parc == 'DKT_LR':
            r = np.array([k[2:] for k in s.keys]); u = [k for k in dict.fromkeys(r) if (r == k).sum() == 2]; ix = [np.flatnonzero(r == k) for k in u]; s.X = {c: np.stack([v[:, i].mean(1) for i in ix], 1) for c, v in s.X.items()}; s.keys = np.array(u); s.lobe = s.lobe[[i[0] for i in ix]]
    def pc(s, *n):
        """person covariates, missing values set to the median"""
        o = []
        for k in n: v = (s.demo[k] if k in s.demo else s.q[k] if k in s.q else s.phys[k]).to_numpy(float); o.append(np.where(np.isfinite(v), v, np.nanmedian(v)))
        return o
