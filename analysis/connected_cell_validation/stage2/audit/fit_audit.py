from common import *
from scipy.interpolate import PchipInterpolator
BANK=r"C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz"
z=np.load(BANK,allow_pickle=True)
keep=(~z['is_free_water'])&(z['vis']>=0.40)&(z['vis']<=0.99)
X=z['vectors'][keep].reshape(-1,2,25); bv=z['b_values']
rho=z['rhos'][keep]/1e6; V=z['Vs'][keep]; kio=z['kios'][keep]; w=z['weights'][keep]; q=w/w.sum()
print("members",keep.sum(),"b0 col range",X[:,:,0].min(),X[:,:,0].max(),"V pL range",V.min(),V.max(),"k",kio.min(),kio.max(),"k==0 n",(kio==0).sum())
sh=idx9("CDMD"); bs=np.array([B for B in list(U.B_SHORT)+list(U.B_LONG)])
pairsel=np.array([a for a,b in sh])  # 0 or 1
lnX=np.log(np.clip(X,1e-12,None))
Ls=np.empty((X.shape[0],9))
for j,(pr,b) in enumerate(zip(pairsel,bs)):
    f=PchipInterpolator(bv,lnX[:,pr,:],axis=1); Ls[:,j]=np.exp(f(b))
sig=U.SIGMA_M*np.sqrt(64/U.N_DIR_9)
lnV=np.log(V*1000)  # um^3
def wq(x,w,p):
    o=np.argsort(x); c=np.cumsum(w[o]); c/=c[-1]; return float(np.interp(p,c,x[o]))
def fit(S9,kdraw=True):
    L=(((S9[None,:]-Ls)/sig)**2).sum(1); Lm=L.min(); post=q*np.exp(-(L-Lm)/2); post/=post.sum()
    return dict(chi2_min=float(Lm),lnV_med=wq(lnV,post,0.5),lnV_mean=float((post*lnV).sum()),
      k_q025=wq(kio,post,.025),k_med=wq(kio,post,.5),k_q975=wq(kio,post,.975),
      dchi2_k0=float(L[kio==0].min()-Lm),argmin_lnV=float(lnV[np.argmin(L)]))
def vox(Sp): # Sp (nb,8,32) -> (nb,9)
    S=np.empty((Sp.shape[0],9))
    for j,(a,b) in enumerate(sh):
        S0=Sp[:,a,U.b_col(0.0)]; S[:,j]=(0.8*Sp[:,a,b]+0.2*np.exp(-U.B_COLUMNS[b]*3.0/1000))/(0.8*S0+0.2)
    return S
out={}
runs=["vox_rad_thick_l40_D3","vox_cap_thick_l40_D3","vox_rad_thin_D3","vox_cap_thin_D3","vox_sph_match_D3","vox_sph_R6_D3"]
jk={}
for r in runs:
    Sp=arr(r,"S_powder"); S9=vox(Sp); f=fit(S9.mean(0))
    jm=[]
    for i in range(16):
        jm.append(fit(np.delete(S9,i,0).mean(0))["lnV_mean"])
    jm=np.array(jm); se=float(np.sqrt(15/16*((jm-jm.mean())**2).sum()))
    Vt=meta(r)["info"]["geometry"]["V_um3"]
    f.update(jk_se_lnVmean=se,V_true_um3=Vt,r_med=f["lnV_med"]-np.log(Vt),r_mean=f["lnV_mean"]-np.log(Vt))
    # signal residuals
    f["resid_sigma_units_at_argmin"]=None
    out[r]=f; jk[r]=jm
    print(r,{a:(round(b,4) if isinstance(b,float) else b) for a,b in f.items()})
def e3(a,b):
    d=out[a]["lnV_med"]-out[b]["lnV_med"]; dm=out[a]["lnV_mean"]-out[b]["lnV_mean"]
    se=np.hypot(out[a]["jk_se_lnVmean"],out[b]["jk_se_lnVmean"]); return dict(E3_med=d,E3_mean=dm,SE=float(se))
out["E3_thick"]=e3("vox_rad_thick_l40_D3","vox_cap_thick_l40_D3")
out["E3_thin"]=e3("vox_rad_thin_D3","vox_cap_thin_D3")
print(out["E3_thick"],out["E3_thin"])
json.dump(out,open(ROOT+"/stage2/audit/fit_audit.json","w"),indent=1,default=float)
