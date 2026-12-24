"""Validated shell measurement core. Raw AxCaliber diagnostic mode is NOT a release."""
from pathlib import Path
import hashlib, json, gzip, argparse
import numpy as np
import pandas as pd
import nibabel as nib
from account import SOURCE, PRIVATE

CHARMED = [200,500,1200,2400,4000,6000]
AX = {1:(18,[2200,4400]),2:(30,[4000,8000]),3:(42,[5800,11600]),4:(55,[7750,15500])}

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def same_grid(img, other):
    if img.shape[:3] != other.shape[:3] or not np.allclose(img.affine,other.affine,atol=1e-4):
        raise ValueError('Grid mismatch; explicit verified registration required')

def gradients(bval,bvec,n):
    b=np.loadtxt(bval).reshape(-1); g=np.loadtxt(bvec)
    if g.shape != (3,n) or b.shape != (n,) or not np.isfinite(b).all() or not np.isfinite(g).all() or (b<0).any():
        raise ValueError('Invalid gradient table')
    if np.any(abs(np.linalg.norm(g[:,b>=50],axis=0)-1)>0.05): raise ValueError('Non-unit diffusion vectors')
    return b,g.T

def shell_indices(b,nom):
    b=np.asarray(b); labels=np.argmin(abs(b[:,None]-np.array(nom)[None,:]),axis=1)
    idx={0:np.flatnonzero(b<50)}
    for i,s in enumerate(nom):
        ix=np.flatnonzero((b>=50)&(labels==i)); idx[s]=ix
        if not len(ix) or np.any(abs(b[ix]-s)>max(30,0.035*s)): raise ValueError(f'Unexpected or absent shell {s}')
    if len(idx[0])<2: raise ValueError('Insufficient b0 for signal normalization')
    return idx

def maps(data,b,nom):
    idx=shell_indices(b,nom); baseline=data[...,idx[0]].mean(-1)
    valid=np.isfinite(data).all(-1)&(baseline>0)
    def normalize(x):
        return np.divide(x,baseline,out=np.full(baseline.shape,np.nan,dtype=np.float32),where=valid)
    out={'b0_mean':np.where(valid,baseline,np.nan),'b0_cv':normalize(data[...,idx[0]].std(-1,ddof=1))}
    for s in nom:
        z=data[...,idx[s]]; out[f'S_{s}']=normalize(z.mean(-1))
        # Directional dispersion, not thermal noise or test-retest reliability.
        out[f'dir_sd_{s}']=normalize(z.std(-1,ddof=1))
        out[f'dir_halfdiff_{s}']=normalize(z[...,::2].mean(-1)-z[...,1::2].mean(-1))
    if nom==CHARMED:
        with np.errstate(divide='ignore',invalid='ignore'):
            l={s:np.log(np.where(out[f'S_{s}']>0,out[f'S_{s}'],np.nan)) for s in [2400,4000,6000]}
        out['H']=l[6000]-l[2400]
        out['high_b_slope']=-out['H']/3600
        out['high_b_curvature']=(l[6000]-l[4000])/2000-(l[4000]-l[2400])/1600
    return out,idx

def tensor_maps(data,b,g,mask):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    from dipy.reconst.dki import DiffusionKurtosisModel
    out={}
    # DTI uses b0 and 500/1200; omit b200 to reduce perfusion contamination.
    si=shell_indices(b,CHARMED)
    for typ,sets,model in [('DTI',[0,500,1200],TensorModel),('DKI',[0,500,1200,2400],DiffusionKurtosisModel)]:
        ix=np.sort(np.concatenate([si[s] for s in sets]))
        x=data[...,ix]; good=mask&np.isfinite(x).all(-1)&(x>0).all(-1)
        if not good.any(): raise ValueError(f'No valid {typ} voxels')
        gt=gradient_table(b[ix],bvecs=g[ix],b0_threshold=49)
        obj=model(gt,fit_method='WLS')
        if hasattr(obj,'design_matrix') and np.linalg.matrix_rank(obj.design_matrix)<obj.design_matrix.shape[1]: raise ValueError(f'Rank deficient {typ}')
        fit=obj.fit(x,mask=good)
        if typ=='DTI':
            out.update(MD=np.where(good,fit.md,np.nan),FA=np.where(good,fit.fa,np.nan))
        else:
            # Unclipped mean kurtosis; physically implausible estimates flagged, never silently clipped.
            mk=fit.mk(min_kurtosis=-np.inf,max_kurtosis=np.inf)
            out['MK']=np.where(good,mk,np.nan)
            out['MK_implausible']=np.where(good,(~np.isfinite(mk)|(mk<0)|(mk>3)).astype(float),np.nan)
    return out

def save_maps(out,img,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for k,v in out.items():
        nib.save(nib.Nifti1Image(v.astype(np.float32),img.affine),dest/f'{k}.nii.gz')

def validate_raw():
    rows=[]
    for subject in ['sub-00395','sub-01187']:
        for i,(delta,nom) in AX.items():
            stem=SOURCE/subject/'ses-02/dwi'/f'{subject}_ses-02_acq-AxCaliber{i}_dir-AP_part-mag_dwi'
            paths={e:Path(str(stem)+e) for e in ['.nii.gz','.bval','.bvec','.json']}
            with gzip.open(paths['.nii.gz'],'rb') as f:
                while f.read(2**20): pass # validates entire gzip CRC, not just header
            img=nib.load(paths['.nii.gz']); b,g=gradients(paths['.bval'],paths['.bvec'],img.shape[3]); meta=json.loads(paths['.json'].read_text())
            if float(meta['t_bdel'])!=delta or abs(meta['EchoTime']-.080)>1e-6 or meta['PhaseEncodingDirection']!='j-': raise ValueError('AxCaliber metadata mismatch')
            data=img.get_fdata(dtype=np.float32); out,idx=maps(data,b,nom)
            if len(idx[0])!=6 or any(len(idx[s])!=30 for s in nom): raise ValueError('Unexpected AxCaliber volume counts')
            dest=PRIVATE/'raw_diagnostics'/subject/f'AxCaliber{i}'; save_maps(out,img,dest)
            prov={'source_files':{e:{'path':str(p.relative_to(SOURCE)), 'sha256':digest(p),'bytes':p.stat().st_size} for e,p in paths.items()},'state':'RAW_UNCORRECTED_NOT_FOR_W1_W3','shape':img.shape,'voxel_mm':img.header.get_zooms()[:3],'TE_s':meta['EchoTime'],'Delta_ms':delta,'small_delta_ms_published':7,'small_delta_sidecar_verified':False,'PE':meta['PhaseEncodingDirection'],'readout_s':meta.get('TotalReadoutTime'),'protocol':meta.get('ProtocolName')}
            (dest/'provenance.json').write_text(json.dumps(prov,indent=2,default=lambda x:float(x))+'\n')
            for s,ix in idx.items(): rows.append({'participant_id':subject,'acquisition':f'AxCaliber{i}','delta_ms':delta,'TE_ms':80,'nominal_b':s,'actual_b_min':float(b[ix].min()),'actual_b_max':float(b[ix].max()),'n_volumes':len(ix),'state':prov['state']})
            print(subject,i,'verified gzip, gradients, timing; raw maps only',flush=True)
    pd.DataFrame(rows).to_csv(PRIVATE/'raw_axcaliber_shell_manifest.csv',index=False)

def corrected(manifest):
    """Consumes only externally QC-reviewed AP corrected CHARMED, never raw AP."""
    m=json.loads(Path(manifest).read_text())
    if m['qc_status']!='accepted' or not m['qc_review_receipt'] or m['processing_state']!='susceptibility_motion_eddy_corrected' or not m['gradient_correction_provenance']:
        raise ValueError('Corrected input requires explicit QC and correction provenance')
    img=nib.load(m['dwi']); maskimg=nib.load(m['mask']); same_grid(img,maskimg)
    b,g=gradients(m['bval'],m['rotated_bvec'],img.shape[3]); data=img.get_fdata(dtype=np.float32); mask=np.asarray(maskimg.dataobj)>0
    out,idx=maps(data,b,CHARMED)
    meta=json.loads(Path(m['ap_sidecar']).read_text())
    if abs(float(meta['EchoTime'])-.059)>1e-6: raise ValueError('Unexpected CHARMED TE')
    if len(idx[0])!=13 or [len(idx[s]) for s in CHARMED]!=[20,20,30,61,61,61]: raise ValueError('Noncanonical AP counts: inspect and document rather than silently pool PA/repeats')
    out.update(tensor_maps(data,b,g,mask))
    out={k:np.where(mask,v,np.nan) for k,v in out.items()}
    dest=PRIVATE/'corrected_maps'/m['participant_id']; save_maps(out,img,dest)
    m['sha256']={k:digest(m[k]) for k in ['dwi','mask','bval','rotated_bvec','ap_sidecar']}
    m['shell_counts']={str(s):len(ix) for s,ix in idx.items()}; (dest/'provenance.json').write_text(json.dumps(m,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw-ax-check',action='store_true'); p.add_argument('--corrected-manifest'); a=p.parse_args()
    if a.raw_ax_check: validate_raw()
    elif a.corrected_manifest: corrected(a.corrected_manifest)
    else: p.error('Specify --raw-ax-check or --corrected-manifest')
