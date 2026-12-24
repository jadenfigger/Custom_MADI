"""FSL topup/eddy adapter, canonical single-run CHARMED only (not executed here).

Manifest inputs are explicit stem paths (no suffix): ap, pa, participant_id.
AP-only corrected product and rotated gradients are exported after joint eddy.
Human QC + gradient provenance review are required before diffusion.py accepts it.
"""
import argparse, json, shutil, subprocess, re
from pathlib import Path
import numpy as np
import nibabel as nib
from diffusion import gradients, same_grid, shell_indices, CHARMED, digest
from account import PRIVATE

def run(*args):
    print(' '.join(map(str,args)),flush=True); subprocess.run(list(map(str,args)),check=True)

def read(stem):
    img=nib.load(stem+'.nii.gz'); j=json.loads(Path(stem+'.json').read_text()); b,g=gradients(stem+'.bval',stem+'.bvec',img.shape[3]); return img,j,b,g

def acqrow(j):
    pe=j['PhaseEncodingDirection']; x=[0.,0.,0.]
    if pe not in ['i','i-','j','j-','k','k-']: raise ValueError('Invalid PE')
    x['ijk'.index(pe[0])]=-1 if pe.endswith('-') else 1
    t=float(j['TotalReadoutTime'])
    if not 0<t<1: raise ValueError('Invalid readout time')
    return x+[t]

def main(manifest,eddy):
    m=json.loads(Path(manifest).read_text()); s=m['participant_id']
    if not re.fullmatch(r'sub-\d{5}',s): raise ValueError('Invalid subject')
    for tool in ['topup','bet',eddy,'eddy_quad']:
        if not shutil.which(tool): raise RuntimeError(f'Missing {tool}')
    ap,ja,ba,ga=read(m['ap']); pa,jp,bp,gp=read(m['pa']); same_grid(ap,pa)
    for j in [ja,jp]:
        if abs(float(j['EchoTime'])-.059)>1e-6: raise ValueError('Unexpected TE')
    ai=shell_indices(ba,CHARMED); pi=shell_indices(bp,[1200]); ra,rp=acqrow(ja),acqrow(jp)
    if not np.allclose(ra[:3],-np.array(rp[:3])) or not np.isclose(ra[3],rp[3]): raise ValueError('PE/readout mismatch')
    if [len(ai[x]) for x in [0]+CHARMED]!=[13,20,20,30,61,61,61] or [len(pi[x]) for x in [0,1200]]!=[3,30]: raise ValueError('Noncanonical AP/PA: manual adjudication')
    dest=PRIVATE/'preprocessing'/s; dest.mkdir(parents=True,exist_ok=False)
    def save(x,n): nib.save(nib.Nifti1Image(x.astype(np.float32),ap.affine),dest/n)
    A=ap.get_fdata(dtype=np.float32); P=pa.get_fdata(dtype=np.float32)
    save(np.concatenate([A,P],axis=3),'joint.nii.gz'); save(np.stack([A[...,ai[0]].mean(-1),P[...,pi[0]].mean(-1)],axis=-1),'b0_pair.nii.gz')
    np.savetxt(dest/'acqparams.txt',[ra,rp],fmt='%.9g'); np.savetxt(dest/'index.txt',[np.r_[np.ones(len(ba)),np.full(len(bp),2)]],fmt='%d')
    np.savetxt(dest/'joint.bval',[np.r_[ba,bp]],fmt='%.8g'); np.savetxt(dest/'joint.bvec',np.vstack([ga,gp]).T,fmt='%.8g')
    run('topup',f'--imain={dest}/b0_pair.nii.gz',f'--datain={dest}/acqparams.txt','--config=b02b0.cnf',f'--out={dest}/topup',f'--iout={dest}/b0_unwarped')
    b0=nib.load(dest/'b0_unwarped.nii.gz'); save(b0.get_fdata(dtype=np.float32).mean(-1),'b0_unwarped_mean.nii.gz')
    run('bet',dest/'b0_unwarped_mean.nii.gz',dest/'brain.nii.gz','-m','-f','0.3')
    run(eddy,f'--imain={dest}/joint.nii.gz',f'--mask={dest}/brain_mask.nii.gz',f'--acqp={dest}/acqparams.txt',f'--index={dest}/index.txt',f'--bvecs={dest}/joint.bvec',f'--bvals={dest}/joint.bval',f'--topup={dest}/topup','--repol',f'--out={dest}/eddy')
    run('eddy_quad',dest/'eddy','-idx',dest/'index.txt','-par',dest/'acqparams.txt','-m',dest/'brain_mask.nii.gz','-b',dest/'joint.bval','-g',dest/'joint.bvec','-o',dest/'qc')
    corr=nib.load(dest/'eddy.nii.gz'); same_grid(ap,corr); rb=np.loadtxt(dest/'eddy.eddy_rotated_bvecs'); assert rb.shape==(3,len(ba)+len(bp))
    save(np.asarray(corr.dataobj)[...,:len(ba)],'corrected_AP.nii.gz'); np.savetxt(dest/'AP_rotated.bvec',rb[:,:len(ba)],fmt='%.9g')
    out={'participant_id':s,'dwi':str(dest/'corrected_AP.nii.gz'),'mask':str(dest/'brain_mask.nii.gz'),'bval':m['ap']+'.bval','rotated_bvec':str(dest/'AP_rotated.bvec'),'ap_sidecar':m['ap']+'.json','processing_state':'susceptibility_motion_eddy_corrected','qc_status':'pending_review','qc_review_receipt':'','gradient_correction_provenance':'','input_sha256':{m[k]+e:digest(m[k]+e) for k in ['ap','pa'] for e in ['.nii.gz','.json','.bval','.bvec']}}
    (dest/'corrected_manifest_pending.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--eddy',default='eddy_openmp'); args=p.parse_args(); main(args.manifest,args.eddy)
