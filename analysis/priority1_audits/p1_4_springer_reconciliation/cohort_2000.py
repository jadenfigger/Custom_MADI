import os,sys,gzip,json,time
from pathlib import Path
import numpy as np,pandas as pd,nibabel as nib
from scipy.special import logsumexp
from scipy.interpolate import interp1d
ROOT=Path.cwd(); OUT=ROOT/'analysis/priority1_audits/p1_4_springer_reconciliation'; sys.path.insert(0,str(ROOT/'analysis/cdmd_cohort/scripts'));import common as C
lib=np.load(ROOT/'analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz'); keep=(lib['vis']>=.4)&(lib['vis']<=.99)&(~lib['is_free_water'].astype(bool)); ix=np.flatnonzero(keep);par=np.column_stack((lib['kios'][ix],lib['rhos'][ix]/1e6,lib['Vs'][ix]));logw=np.log(lib['weights'][ix]);bv=lib['b_values'];nb=len(bv);vec=lib['vectors'][ix];
def mat(tri):return np.ascontiguousarray(np.column_stack([vec[:,(0 if D==19 else 1)*nb+np.where(bv==b)[0][0]] for D,b in tri]),dtype=np.float32)
trip={'L2s':[(49,200),(49,950),(49,2300),(49,4250)],'A2':[(49,2300),(49,4250),(49,6750)],'L8':[(19,50),(19,350),(19,800),(19,1500),(19,2400),(19,3450),(19,4750),(19,6000),(49,200),(49,950),(49,2300),(49,4250),(49,6750),(49,9850)],'A8':[(19,1500),(19,2400),(19,3450),(19,4750),(19,6000),(49,2300),(49,4250),(49,6750),(49,9850)]}; mats={k:mat(t) for k,t in trip.items()}
def calc(M,L):
 result=[];l2=np.sum(L*L,axis=1)
 for start in range(0,len(M),100):
  x=np.ascontiguousarray(M[start:start+100],dtype=np.float32); sse=np.maximum(np.sum(x*x,axis=1)[:,None]+l2[None,:]-2*x@L.T,0);im=np.argmin(sse,axis=1);lw=logw[None,:]-sse.astype(np.float64)/(2*.010934**2);w=np.exp(lw-logsumexp(lw,axis=1)[:,None]);result.append((par[im],w@par))
 return np.concatenate([r[0] for r in result]),np.concatenate([r[1] for r in result])
regions=['cortical_GM','cerebral_WM','thalamus','caudate','putamen','hippocampus']; rows=[];vs=[];weight_rows=[];weight_vs=[];rng=np.random.default_rng(1404);audit=[]
four_b=np.array([200.,950.,2300.,4250.]);five_b=np.array([200.,950.,2300.,4250.,6750.]);target_b=np.linspace(333.,5000.,15)
L4=mat([(49,int(b)) for b in four_b]);L5=mat([(49,int(b)) for b in five_b])
L15_linear=interp1d(four_b,L4,axis=1,fill_value='extrapolate')(target_b)
L15_anchor=interp1d(five_b,L5,axis=1,fill_value='extrapolate')(target_b)
L15_flat=np.column_stack([np.interp(target_b,four_b,row) for row in L4]).T
for s in range(1,15):
 tic=time.time();sub=f'sub-{s:03d}';geom=C.get_geom(sub,'ses-01','real'); ridx=geom.region_idx(); sampled=[];labels=[]
 for j,reg in enumerate(regions):
  p=ridx[reg];n=min(2000,len(p));q=np.sort(rng.choice(p,n,replace=False));sampled.extend(q);labels.extend([j]*n)
 sampled=np.array(sampled);labels=np.array(labels); xyz=np.array(np.unravel_index(sampled,geom.shape)).T
 base=ROOT/f'data/subjects/cdmd/{sub}/ses-01/dwi/{sub}_ses-01_part-real_dwi'; raw=nib.load(str(base)+'.nii.gz');xform=nib.orientations.ornt_transform(nib.orientations.io_orientation(raw.affine),nib.orientations.axcodes2ornt(('R','A','S')));native=nib.affines.apply_affine(nib.orientations.inv_ornt_aff(xform,raw.shape[:3]),xyz).round().astype(int);flat=np.ravel_multi_index(native.T,raw.shape[:3],order='F');r_b=np.loadtxt(str(base)+'.bval');r_d=np.loadtxt(str(base)+'.delta');selection={(D,b):set(np.flatnonzero((r_b==b)&(r_d==D)).tolist()) for D,b in [(19,50),(19,350),(19,800),(49,200),(49,950)]}; assert all(len(v)==32 for v in selection.values()); lookup={v:key for key,volumes in selection.items() for v in volumes}; sums={b:np.zeros(len(sampled),np.float64) for b in selection}; nbytes=int(np.prod(raw.shape[:3])*np.dtype(raw.get_data_dtype()).itemsize)
 with gzip.open(str(base)+'.nii.gz','rb') as f:
  f.read(raw.dataobj.offset)
  for i in range(max(lookup)+1):
   block=f.read(nbytes)
   if i in lookup:sums[lookup[i]]+=np.frombuffer(block,dtype=raw.get_data_dtype())[flat]
 b0=geom.b0.ravel()[sampled]; low={b:sums[b]/32/b0 for b in sums}; values=low.copy()
 for D in [19,49]:
  p=C.prep_file(sub,'ses-01','real',D);img=nib.as_closest_canonical(nib.load(str(p))); data=np.asarray(img.dataobj,dtype=np.float32).reshape(-1,img.shape[-1]);bs=np.loadtxt(C.prep_file(sub,'ses-01','real',D,'bval')).ravel()
  for j,b in enumerate(bs[1:],1):values[D,int(b)]=data[sampled,j]/b0
 if s==1:
  p=ROOT/'data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/sub-001_ses-01_part-real_acq-delta49_desc-shellavg_dwi.nii.gz';img=nib.as_closest_canonical(nib.load(str(p)));vol=np.asarray(img.dataobj,dtype=np.float32).reshape(-1,img.shape[-1]);audit=[float(np.max(abs(low[(49,b)]-vol[sampled,j]/b0))) for j,b in [(1,200),(2,950)]]
 for arm,tri in trip.items():
  M=np.column_stack([values[D,b] for D,b in tri]);a,z=calc(M,mats[arm])
  if arm=='L2s':base_l2_pred=(a,z)
  for method,pred in [('MAP',a),('Bayes',z)]:
   for j,reg in enumerate(regions):
    v=pred[labels==j];rows.append(dict(subject=sub,arm=arm,method=method,region=reg,n=len(v),kio=float(np.median(v[:,0])),rho_1e6=float(np.median(v[:,1])),V=float(np.median(v[:,2])),frac_V_2to4=float(np.mean((v[:,2]>=2)&(v[:,2]<4))),frac_V_ge3=float(np.mean(v[:,2]>=3))))
    if j==0:vs.extend(dict(subject=sub,arm=arm,method=method,V=float(q)) for q in v[:,2])
 # Paired 15-point L2s weighting sensitivity on this same <=2000/ROI sample.
 M4=np.column_stack([values[(49,int(b))] for b in four_b]);M5=np.column_stack([values[(49,int(b))] for b in five_b])
 M15_linear=interp1d(four_b,M4,axis=1,fill_value='extrapolate')(target_b)
 M15_anchor=interp1d(five_b,M5,axis=1,fill_value='extrapolate')(target_b)
 M15_flat=np.column_stack([np.interp(target_b,four_b,row) for row in M4]).T
 assert M15_linear.shape[1]==L15_linear.shape[1]==len(target_b)
 assert M15_anchor.shape[1]==L15_anchor.shape[1]==len(target_b)
 assert M15_flat.shape[1]==L15_flat.shape[1]==len(target_b)
 weight_arms=[('four_measured_baseline',None,None),('15_linear_extrapolated',M15_linear,L15_linear),('15_anchor_6750',M15_anchor,L15_anchor),('15_flat_after_4250',M15_flat,L15_flat)]
 for arm,M,L in weight_arms:
  if arm=='four_measured_baseline':a,z=base_l2_pred
  else:a,z=calc(M,L)
  for method,pred in [('MAP',a),('Bayes',z)]:
   for j,reg in enumerate(regions):
    v=pred[labels==j];weight_rows.append(dict(subject=sub,arm=arm,method=method,region=reg,n=len(v),kio=float(np.median(v[:,0])),rho_1e6=float(np.median(v[:,1])),V=float(np.median(v[:,2])),frac_V_2to4=float(np.mean((v[:,2]>=2)&(v[:,2]<4))),frac_V_ge3=float(np.mean(v[:,2]>=3))))
    if j==0:weight_vs.extend(dict(subject=sub,arm=arm,method=method,V=float(q)) for q in v[:,2])
 pd.DataFrame(rows).to_csv(OUT/'cohort_2000_partial.csv',index=False);pd.DataFrame(weight_rows).to_csv(OUT/'cohort_weight15_paired_2000_partial.csv',index=False);print(sub,'seconds',round(time.time()-tic,1),'sub001 lowb max normalized errors',audit,flush=True);C.get_geom.cache_clear()
pd.DataFrame(rows).to_csv(OUT/'cohort_2000.csv',index=False);pd.DataFrame(vs).to_csv(OUT/'cohort_2000_cortex_V.csv',index=False);pd.DataFrame(weight_rows).to_csv(OUT/'cohort_weight15_paired_2000.csv',index=False);pd.DataFrame(weight_vs).to_csv(OUT/'cohort_weight15_paired_2000_cortex_V.csv',index=False);(OUT/'extraction_audit.json').write_text(json.dumps({'sub001_max_normalized_abs_error_b200_b950':audit,'selection_per_roi':'up to 2000 without replacement; seed 1404; paired arms use identical sampled voxels','source':'raw part-real volumes; float64 arithmetic mean','b0':'prepared common mean of 50 raw b0 volumes','n_directions_lowb':32,'scope':'6 ROI and 14 subjects','weight15_sensitivity':'15 points 333-5000 s/mm2: linear extrapolation from four shells; five-shell interpolation anchored at b6750; and flat extension after b4250'},indent=2))
