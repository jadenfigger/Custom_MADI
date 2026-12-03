"""Independent raw-moment / raw-library checks of the magnitude revision."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import uniform_filter
from scipy.interpolate import PchipInterpolator

HERE=Path(__file__).resolve().parent
POST=HERE.parents[1]
REPO=POST.parents[1]
sys.path.insert(0,str(REPO/'analysis/cdmd_cohort/scripts'))
import common

def main():
    work=POST/'work'
    mag=np.load(work/'cdmdmag_sub-002_maps.npz')
    real=np.load(work/'cdmdreal_sub-002_maps.npz')
    np.testing.assert_array_equal(mag['affine'],real['affine'])
    np.testing.assert_array_equal(mag['shells'],real['shells'])
    geom=common.get_geom('sub-002','ses-01','real')
    roi=np.zeros(geom.shape,bool)
    roi.flat[geom.region_idx()['cortical_GM']]=True
    transform=nib.orientations.ornt_transform(
        nib.orientations.axcodes2ornt(('R','A','S')),
        nib.orientations.io_orientation(mag['affine']))
    roi=nib.orientations.apply_orientation(roi,transform)
    assert roi.sum()==60786
    shells=np.array([(19,b) for b in [1500,2400,3450,4750,6000]]+
                    [(49,b) for b in [2300,4250,6750,9850]])
    indices=[int(np.flatnonzero(np.all(mag['shells']==s,axis=1))[0]) for s in shells]
    low=int(np.flatnonzero(np.all(mag['shells']==[19,50],axis=1))[0])
    variance=uniform_filter(mag['halfdiff'][low].astype(float)**2,size=5).clip(min=0)
    sigma2=variance*mag['n_dirs'][low]/4
    msq=mag['msq'][indices].astype(float)
    corrected=np.sqrt(np.maximum(msq-2*sigma2[None],0))
    median=np.median(corrected[:,roi],axis=1)
    oldmedian=np.median(real['mean'][indices][:,roi].astype(float),axis=1)
    archived=pd.read_csv(POST/'cortical_decay_figures/shell_signals_and_residuals.csv')
    np.testing.assert_allclose(oldmedian,archived[archived.dataset=='CDMD sub-002'].observed,atol=1e-12)
    raw=np.load(work/'lib_d8_D19-49_allb_rhoV2x.npz')
    eligible=(~raw['is_free_water'])&(raw['vis']>=.4)&(raw['vis']<=.99)
    logS=np.log(np.clip(raw['vectors'][eligible],1e-12,None)).reshape(eligible.sum(),len(raw['pair_Deltas']),int(raw['n_b']))
    interp=[PchipInterpolator(raw['b_values'],a,axis=1) for a in logS.transpose(1,0,2)]
    L=np.column_stack([np.exp(interp[int(np.argmin(abs(raw['pair_Deltas']-d)))](b)) for d,b in shells])
    parameters={p:raw[k][eligible].astype(float)/scale for p,k,scale in [('kio','kios',1),('V','Vs',1),('rho','rhos',1e6)]}
    nodes=np.unique(parameters['kio'])
    edges=np.r_[nodes[0],(nodes[1:]+nodes[:-1])/2,nodes[-1]]
    prior=np.diff(edges)[np.searchsorted(nodes,parameters['kio'])]
    results={}
    for label,y in [('real',oldmedian),('magnitude_corrected',median)]:
        score=np.square((L-y)/.010934).sum(1)
        best=score.argmin()
        w=np.exp(-.5*(score-score.min()))*prior
        w/=w.sum()
        summary={'chi2_min':float(score.min()),'best':{k:float(v[best]) for k,v in parameters.items()}}
        for key,v in parameters.items():
            order=np.argsort(v)
            summary[key+'_quantiles']=np.interp([.025,.5,.975],np.cumsum(w[order]),v[order]).tolist()
        results[label]=summary
    output={'n_CDMD_cortex':int(roi.sum()),'CDMD_shells':shells.tolist(),
            'CDMD_real_medians':oldmedian.tolist(),'CDMD_magnitude_medians':median.tolist(),
            'CDMD_sigma_volume_median':float(np.median(np.sqrt(sigma2[roi]))),
            'all9':results}
    # Optional checks against the newly produced map cache, without plot helpers.
    cachepath=HERE/'magnitude_map_cache.npz'
    if cachepath.exists():
        cache=np.load(cachepath)
        mask=cache['CDMD__mask']
        saved=cache['CDMD__maps'][mask]
        expected=corrected[:,:,:,75][:,mask].T
        np.testing.assert_allclose(expected,cache['CDMD__signals'],rtol=1e-12,atol=1e-12)
        nominal=np.column_stack([raw[k][eligible] for k in ['nominal_kios','nominal_Vs','nominal_rhos']])
        nominal[:,2]/=1e6
        physical_prior=raw['weights'][eligible]
        errors=[]
        for voxel in [15,len(expected)//2,len(expected)-22]:
            ll=-.5*np.square((L-expected[voxel])/.010934).sum(1)
            w=physical_prior*np.exp(ll-ll.max());w/=w.sum()
            check=w@nominal
            np.testing.assert_allclose(check,saved[voxel],rtol=1e-10,atol=1e-10)
            errors.append(float(abs(check-saved[voxel]).max()))
        output['map_check_max_error']=max(errors)
        old=np.load(HERE.parent/'map_cache.npz')
        for key in ['maps','mask','signals','sigma_map','affine']:
            np.testing.assert_array_equal(cache['C2__'+key],old['C2__'+key])
        output['C2_maps_unchanged']=True
    (HERE/'magnitude_independent_check.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
