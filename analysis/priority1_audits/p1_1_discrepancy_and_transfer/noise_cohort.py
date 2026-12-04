"""Stream 14 original real-valued DWIs for b0 and split-direction noise proxies."""
import sys
from pathlib import Path
import nibabel as nib,numpy as np
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scripts')); from prepare_cdmd_inputs import iter_volumes
shells=[(19.,1500.),(19.,2400.),(19.,3450.),(19.,4750.),(19.,6000.),(49.,2300.),(49.,4250.),(49.,6750.),(49.,9850.)]
for n in range(1,15):
 sub=f'sub-{n:03d}'; p=R/f'data/subjects/cdmd/{sub}/ses-01/dwi/{sub}_ses-01_part-real_dwi'; img=nib.load(str(p)+'.nii.gz'); b=np.loadtxt(str(p)+'.bval'); d=np.loadtxt(str(p)+'.delta')
 z=np.load(O/f'{sub}_roi_a8.npz'); ras=z['ras']; idx=np.arange(np.prod(img.shape[:3]),dtype=np.float64).reshape(img.shape[:3]); can=nib.as_closest_canonical(nib.Nifti1Image(idx,img.affine)); native=np.rint(np.asanyarray(can.dataobj)).astype(np.int64).ravel()[ras]; ijk=np.unravel_index(native,img.shape[:3])
 sums=np.zeros((9,2,len(ras))); count=np.zeros((9,2),int); b0=[]
 for i,vol in iter_volumes(img):
  if b[i]<50: b0.append(vol[ijk].astype(float)); continue
  s=(d[i],b[i])
  if s in shells:
   j=shells.index(s); h=int(count[j].sum()%2); sums[j,h]+=vol[ijk]; count[j,h]+=1
 b0=np.array(b0); m=b0.mean(0); rel=b0.std(0,ddof=1)/m; halves=sums/count[:,:,None]/m; diff=halves[:,0]-halves[:,1]
 halfnoise=[]; b0rel=[]
 for region in range(6):
  use=z['region']==region; ds=diff[:,use]; halfnoise.append(1.4826*np.median(np.abs(ds-np.median(ds,axis=1)[:,None]),axis=1)/2); b0rel.append(np.median(rel[use]))
 np.savez_compressed(O/f'{sub}_noise.npz',half_sigma=np.array(halfnoise),b0_rel_sigma=np.array(b0rel),n_b0=len(b0),counts=count,shells=np.array(shells)); print(sub,len(b0),np.round(b0rel,4),flush=True)
