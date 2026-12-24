"""Aggregate verified native-DWI maps using independently registered fractional parcels.
No atlas registration is implied by this utility; manifest must reference reviewed transforms.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from account import PRIVATE
from diffusion import CHARMED, same_grid, digest

def aggregate(signals, fraction, gm, wm, csf, threshold):
    valid=np.logical_and.reduce([np.isfinite(signals[f'S_{b}'])&(signals[f'S_{b}']>0) for b in CHARMED])
    use=valid & (gm>=threshold) & (fraction>0)
    w=np.where(use,fraction,0); total=w.sum(); allweight=fraction.sum()
    def avg(x):
        good=np.isfinite(x)&use; v=w[good].sum()
        return float(np.sum(x[good]*w[good])/v) if v>0 else np.nan
    out={k:avg(x) for k,x in signals.items()}
    if 'H' in out: out['H_voxel_mean']=out.pop('H')
    s2,s6=out['S_2400'],out['S_6000']; out['H']=float(np.log(s6)-np.log(s2)) if s2>0 and s6>0 else np.nan
    out['high_b_slope']=-out['H']/3600
    out['high_b_curvature']=(np.log(s6)-np.log(out['S_4000']))/2000-(np.log(out['S_4000'])-np.log(s2))/1600 if s2>0 and s6>0 and out['S_4000']>0 else np.nan
    out.update(gm_fraction=avg(gm),wm_fraction=avg(wm),csf_fraction=avg(csf),effective_voxels=float(total),coverage=float(total/allweight) if allweight>0 else 0)
    return out

def main(manifest):
    m=json.loads(Path(manifest).read_text()); sid=m['participant_id']; assert re.fullmatch(r'sub-\d{5}',sid)
    if m['registration_qc']!='accepted' or not m['registration_receipt'] or not m['transform_paths']: raise ValueError('Only reviewed spatial inputs allowed')
    mapsdir=PRIVATE/'corrected_maps'/sid; provenance=json.loads((mapsdir/'provenance.json').read_text())
    if provenance['qc_status']!='accepted': raise ValueError('DWI not accepted')
    ref=nib.load(mapsdir/'S_2400.nii.gz')
    def load(p):
        im=nib.load(p); same_grid(im,ref); return im.get_fdata(dtype=np.float32)
    tissue={k:load(m[k]) for k in ['gm','wm','csf']}
    for x in tissue.values():
        if not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError('Invalid tissue fractions')
    if np.any(sum(tissue.values())>1.01): raise ValueError('Fractions exceed unity')
    signals={p.name.removesuffix('.nii.gz'):load(p) for p in mapsdir.glob('*.nii.gz')}
    if 'qmt_pool_fraction' in m: signals['qmt_pool_fraction']=load(m['qmt_pool_fraction'])
    if 'qmt_pool_fraction' in signals and not m.get('qmt_provenance'): raise ValueError('qMT model provenance required')
    rows=[]
    for parcel in m['parcels']:
        f=load(parcel['fraction']); assert np.isfinite(f).all() and (f>=0).all() and (f<=1).all()
        if parcel['hemisphere'] not in ['L','R']: raise ValueError('Invalid hemisphere')
        for threshold in [.5,.7,.8]:
            v=aggregate(signals,f,**tissue,threshold=threshold)
            qc='pass' if v['effective_voxels']>=10 and v['coverage']>=.20 else 'insufficient_support'
            for key,value in v.items():
                rows.append(dict(participant_id=sid,hemisphere=parcel['hemisphere'],parcel=parcel['name'],atlas=m['atlas'],gm_threshold=threshold,measurement=key,value=value,qc=qc,source=str(mapsdir),registration_receipt=m['registration_receipt'],units='mm2/s' if key in ['MD','high_b_slope','high_b_curvature'] else ('scanner_intensity' if key=='b0_mean' else ('voxel' if key=='effective_voxels' else '1'))))
    dest=PRIVATE/'regional'/sid; dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'measurements.csv',index=False)
    m['sha256']={p:digest(p) for p in [m['gm'],m['wm'],m['csf'],*m['transform_paths'],*[x['fraction'] for x in m['parcels']]]}; (dest/'provenance.json').write_text(json.dumps(m,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('manifest'); main(p.parse_args().manifest)
