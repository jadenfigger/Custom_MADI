"""Independent meeting checks: direct tables and raw NPZ, no worker fit/plot helpers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import erf

HERE = Path(__file__).resolve().parent
POST = HERE.parent
TAB = POST / 'alternative_substrate_comparison/tables'
SIG = .010934
B = np.array([1500,2400,3450,4750,6000,2300,4250,6750,9850.])

def main():
    fits = pd.read_csv(TAB/'primary_fits.csv')
    pairs = pd.read_csv(TAB/'primary_pairs.csv')
    signals = pd.read_csv(TAB/'synthetic_signals.csv')
    cortical = pd.read_csv(POST/'cortical_decay_figures/shell_signals_and_residuals.csv')
    output = {'checks': {}, 'summary': {}, 'tissue15': [], 'cortex': {}}
    residual_cols = [x for x in fits if x.startswith('res[')]
    np.testing.assert_allclose((fits[residual_cols]**2).sum(axis=1),fits.chi2,atol=1e-10)
    output['checks']['separate_scores_from_residuals'] = len(fits)
    for _, row in pairs.iterrows():
        rows = fits[(fits.tissue_id==row.tissue_id)&(fits.amp_mode==row.amp_mode)].set_index('protocol')
        for par in ['V','kio','rho','vi','a']:
            for prot in ['CDMD','C2']:
                np.testing.assert_allclose(row[f'{par}_{prot}'], rows.loc[prot,par],rtol=1e-12)
        for par in ['V','kio']:
            np.testing.assert_allclose(row[f'{par}_ratio'], rows.loc['C2',par]/rows.loc['CDMD',par],rtol=1e-12)
    output['checks']['pairs_recomputed'] = len(pairs)
    transfer = pd.read_csv(TAB/'transfer_residuals.csv')
    for (tid,mode,direction), group in transfer.groupby(['tissue_id','amp_mode','direction']):
        row = pairs[(pairs.tissue_id==tid)&(pairs.amp_mode==mode)].iloc[0]
        np.testing.assert_allclose((group.resid_sigma_m**2).sum(),row['chi2_tr_'+direction.replace('->','to')],atol=1e-9)
    output['checks']['frozen_transfer_scores_recomputed'] = 288
    for mode,g in pairs.groupby('amp_mode'):
        noex=g[g.tex==1e6]
        output['summary'][mode] = dict(n=len(g),V_ratio_median=float(g.V_ratio.median()),
          kio_ratio_median=float(g.kio_ratio.median()), V_below_065=int((g.V_ratio<.65).sum()),
          V_above_one=int((g.V_ratio>1).sum()), kio_above_13=int((g.kio_ratio>1.3).sum()),
          transfer_excess_ge9=int((g.excess_tr_CDMDtoC2>=9).sum()),
          noex_kio_CDMD=[float(noex.kio_CDMD.min()),float(noex.kio_CDMD.max())],
          noex_kio_C2=[float(noex.kio_C2.min()),float(noex.kio_C2.max())],
          noex_kio_increase=int((noex.kio_C2>noex.kio_CDMD).sum()))
    for prot,stem,ds,dl,label in [('CDMD','d8_D19-49',19,49,'CDMD sub-002'),('C2','d6_D13-30',13,30,'Connectome 2.0 sub-01')]:
        raw=np.load(POST/f'work/lib_{stem}_allb_rhoV2x.npz')
        ok=(~raw['is_free_water'])&(raw['vis']>=.4)&(raw['vis']<=.99)
        logS=np.log(np.clip(raw['vectors'][ok],1e-12,None)).reshape(ok.sum(),len(raw['pair_Deltas']),int(raw['n_b']))
        interpolators=[PchipInterpolator(raw['b_values'],x,axis=1) for x in logS.transpose(1,0,2)]
        X=np.column_stack([np.exp(interpolators[np.argmin(abs(raw['pair_Deltas']-d))](b)) for d,b in zip([ds]*5+[dl]*4,B)])
        # Independently check cached map posterior means from raw library arrays.
        with np.load(HERE/'map_cache.npz') as cache:
            observed=cache[prot+'__signals']
            displayed=cache[prot+'__maps'][cache[prot+'__mask']]
        nominal=np.column_stack([raw[k][ok] for k in ['nominal_kios','nominal_Vs','nominal_rhos']])
        nominal[:,2] /= 1e6
        prior=raw['weights'][ok].astype(float)
        errors=[]
        for voxel in [15,len(observed)//2,len(observed)-22]:
            ll=-.5*np.square((X-observed[voxel])/SIG).sum(axis=1)
            mass=prior*np.exp(ll-ll.max()); mass/=mass.sum()
            mean=mass@nominal
            np.testing.assert_allclose(mean,displayed[voxel],rtol=1e-10,atol=1e-10)
            errors.append(float(np.abs(mean-displayed[voxel]).max()))
        output['checks'][prot+'_map_max_abs_error']=max(errors)
        pars={p:raw[k][ok] for p,k in [('V','Vs'),('kio','kios'),('rho','rhos')]}
        pars['rho']=pars['rho']/1e6
        syn=signals[(signals.tissue_id==15)&(signals.protocol==prot)].iloc[0]
        y=syn[[f'short b{int(b)}' for b in B[:5]]+[f'long b{int(b)}' for b in B[5:]]].to_numpy(float)
        analytic=syn.f*np.sqrt(np.pi/(4*(B/1000)*syn.Di))*erf(np.sqrt((B/1000)*syn.Di))+(1-syn.f)*np.exp(-(B/1000)*syn.De)
        output['checks'][f'{prot}_tissue15_noexchange_limit_maxdiff']=float(np.max(abs(y-analytic)))
        for mode in ['a_fixed','a_profiled']:
            a=np.ones(len(X)) if mode=='a_fixed' else np.clip(X@y/np.sum(X*X,axis=1),.8,1.25)
            scores=np.sum(((y-X*a[:,None])/SIG)**2,axis=1)
            best=int(scores.argmin())
            archived=fits[(fits.tissue_id==15)&(fits.protocol==prot)&(fits.amp_mode==mode)].iloc[0]
            assert best==archived.entry
            np.testing.assert_allclose(scores[best],archived.chi2,atol=1e-10)
            output['tissue15'].append(dict(protocol=prot,amp_mode=mode,V=float(pars['V'][best]),kio=float(pars['kio'][best]),a=float(a[best]),chi2=float(scores[best])))
        c=cortical[cortical.dataset==label]
        assert len(c)==9, (label,len(c))
        y=c.observed.to_numpy()
        scores=np.sum(((y-X)/SIG)**2,axis=1)
        best=int(scores.argmin())
        entry={p:float(v[best]) for p,v in pars.items()}
        vn=raw['nominal_Vs'][ok]
        nodes,idx=np.unique(vn,return_inverse=True)
        minima=np.full(len(nodes),np.inf)
        np.minimum.at(minima,idx,scores)
        use=minima<=scores[best]+3.84
        output['cortex'][prot]=dict(best=entry,chi2=float(scores[best]),nominal_V_profile_span=[float(nodes[use].min()),float(nodes[use].max())])
    (HERE/'verified_numbers.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    main()
