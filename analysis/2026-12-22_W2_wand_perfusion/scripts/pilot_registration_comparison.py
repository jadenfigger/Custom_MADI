import sys; sys.path.insert(0,'analysis/2026-12-22_W2_wand_perfusion/scripts')
from s01_perfusion import *
s=sys.argv[1]; m0,aff=load(OUT/s/'m0.nii.gz'); ctl,_=load(OUT/s/'ctl.nii.gz'); dm_,_=load(OUT/s/'dm_scaled.nii.gz'); mk=m0>.3*np.percentile(m0,98)
M31=np.loadtxt(OUT/s/'ses03T1_to_ses02T1.txt'); T,Ta=anat.labels(s); o=nib.load(P0/f'fastsurfer/{s}/mri/orig.mgz'); of=np.asarray(o.dataobj,np.float32); br=np.asarray(nib.load(P0/f'fastsurfer/{s}/mri/mask.mgz').dataobj)>0
soft=[gaussian_filter(c.astype(np.float32),1.5) for c in [(T>=1000)&(T<3000),np.isin(T,anat.WM),np.isin(T,anat.DEEP),np.isin(T,anat.VENT)]]; iv=np.linalg.inv(Ta)
ijk=np.argwhere(mk)[::3]; w=apply(aff,ijk); c0=w.mean(0)
def score(M):
    fr,_=fractions(T,Ta,M,m0.shape,aff,n=(3,3,3)); b=(fr['gm']+fr['wm']+fr['deep']>.8); q=dm_.ravel()/np.maximum(m0.ravel(),1); q=np.clip(q,*np.percentile(q[b],[2,98])); return round(float(np.corrcoef(q[b],(fr['gm']+fr['deep'])[b])[0,1]),3)
res={'header':M31}
def ants_(fx,fa,mv,tag):
    X=anat.ants_rigid(fx,fa,mv,aff@np.eye(4),str(P2/'scratch'/(s+tag)),header_init=True); return X
# moving expressed in ses-02 frame through M31, so that identity = scanner header
def reg(mv,tag,fx): 
    A2=M31@aff; X=anat.ants_rigid(fx,o.affine,mv,A2,str(P2/'scratch'/(s+tag)),header_init=True); return X@M31
d2=(slice(None,None,2),)*3
fb=np.where(br,of,0); res['MI_M0_brain']=reg(np.where(mk,m0,0),'a',fb); res['MI_M0_head']=reg(m0,'b',of); 
r=ctl/np.maximum(m0,1); med=np.array([np.median(r[...,k][mk[...,k]]) if mk[...,k].sum()>20 else np.nan for k in range(22)]); kk=np.arange(22); g=np.isfinite(med)&(med>.02); fit=np.poly1d(np.polyfit(kk[g],med[g],2))(kk); rn=np.where(mk,np.clip(r/np.maximum(fit,.03),0,3),0)
res['MI_BSratio']=reg(rn,'c',fb)
y=np.stack([np.clip(rn[tuple(ijk.T)],.2,2),np.clip(np.log(m0[tuple(ijk.T)]/np.median(m0[mk])),-1,1)],1); y=(y-y.mean(0))/y.std(0)
def cost(x,pen=True):
    f=np.stack([map_coordinates(q,apply(iv@S0@rigid(x,c0),w).T,order=1) for q in soft]+[np.ones(len(w))],1); b=np.linalg.lstsq(f,y,rcond=None)[0]; return ((y-f@b)**2).mean()+pen*2e-4*((x[:3]/1.)**2+(x[3:]/1.)**2).sum()/3
for nm,S0 in (('tissue_from_header',M31),('tissue_from_MI',res['MI_M0_brain'])):
    z=minimize(cost,np.zeros(6),method='Powell',options=dict(xtol=.05,ftol=1e-6,maxiter=4)); res[nm]=S0@rigid(z.x,c0)
for k,M in res.items():
    d=np.linalg.norm(apply(M,w[::20])-apply(M31,w[::20]),axis=1).mean(); S0=M; print(s,f'{k:20s} shift {d:5.1f} mm  perfusion~GM r {score(M)}  tissue cost {cost(np.zeros(6)):.3f}')
