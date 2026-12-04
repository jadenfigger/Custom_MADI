"""Half-direction proxy for subject 1; streams the original real-valued DWI."""
import sys
from pathlib import Path
import nibabel as nib,numpy as np
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scripts')); from prepare_cdmd_inputs import iter_volumes
p=R/'data/subjects/cdmd/sub-001/ses-01/dwi/sub-001_ses-01_part-real_dwi'
img=nib.load(str(p)+'.nii.gz'); b=np.loadtxt(str(p)+'.bval'); d=np.loadtxt(str(p)+'.delta')
z=np.load(O/'sub-001_roi_a8.npz'); ras=z['ras'][z['region']==0]
idx=np.arange(np.prod(img.shape[:3]),dtype=np.float64).reshape(img.shape[:3]); can=nib.as_closest_canonical(nib.Nifti1Image(idx,img.affine)); native=np.rint(np.asanyarray(can.dataobj)).astype(np.int64).ravel()[ras]; ijk=np.unravel_index(native,img.shape[:3]);
shells=[(19.,1500.),(19.,2400.),(19.,3450.),(19.,4750.),(19.,6000.),(49.,2300.),(49.,4250.),(49.,6750.),(49.,9850.)]
summ=np.zeros((9,2,len(ras))); count=np.zeros((9,2),int); b0=[]
for i,vol in iter_volumes(img):
 if b[i]<50: b0.append(vol[ijk].astype(float)); continue
 s=(d[i],b[i])
 if s in shells:
  j=shells.index(s); h=int(count[j].sum()%2); summ[j,h]+=vol[ijk]; count[j,h]+=1
b0=np.mean(b0,axis=0); half=summ/count[:,:,None]/b0; diff=half[:,0,:]-half[:,1,:]
sig=1.4826*np.median(np.abs(diff-np.median(diff,axis=1)[:,None]),axis=1)/2
np.savez_compressed(O/'sub001_halfnoise.npz',sigma=sig,counts=count,shells=np.array(shells),n_vox=len(ras)); print(sig,flush=True)
