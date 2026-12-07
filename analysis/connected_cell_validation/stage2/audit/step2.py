import sys
exec(open('fit_audit.py').read().split("out={}")[0])
E=json.load(open(ROOT+'/stage2/out/endpoints.json')); out={}
LN=np.log(1000)
D=ROOT+'/stage2/out/fits/'
# 1 compare six runs
rows={}
for r in ["vox_rad_thick_l40_D3","vox_cap_thick_l40_D3","vox_rad_thin_D3","vox_cap_thin_D3","vox_sph_match_D3","vox_sph_R6_D3"]:
    z=np.load(D+r+"__CDMD__CDMD__primary.npz",allow_pickle=True); m=json.load(open(ROOT+'/stage2/audit/fit_audit.json'))[r]
    jk=z['lnV_mean'][1:17]; lse=float(np.sqrt(15/16*((jk-jk.mean())**2).sum()))
    d={k:(float(z[k][0]),m[k]) for k in ['lnV_med','lnV_mean','chi2_min','k_q025','k_med','k_q975','dchi2_k0']}
    d['jkse']=(lse,m['jk_se_lnVmean'])
    rows[r]={k:(v[0],v[1],v[0]+LN-v[1] if k.startswith('lnV') else v[0]-v[1]) for k,v in d.items()}
    print(r,{k:(round(v[2],6)) for k,v in rows[r].items()})
out['six']=rows
# 3a E2
ells=[10,20,40,80,160]; runs=[f"vox_rad_thick_l{l}_D3" for l in ells]
S9={r:vox(arr(r,"S_powder")) for r in runs}
lnVc=np.log([meta(r)["info"]["geometry"]["V_um3"] for r in runs])
def slope(y): return np.polyfit(lnVc,y,1)[0]
pt=np.array([fit(S9[r].mean(0))["lnV_mean"] for r in runs]); b0=slope(pt)
jb=np.array([slope([fit(np.delete(S9[r],i,0).mean(0))["lnV_mean"] for r in runs]) for i in range(16)])
se=float(np.sqrt(15/16*((jb-jb.mean())**2).sum()))
ptm=np.array([fit(S9[r].mean(0))["lnV_med"] for r in runs]); 
print("E2 mean beta",b0,"SE jk",se,"lead",E['primary_D3_CDMD']['E2']['mean']['beta'],E['primary_D3_CDMD']['E2']['mean']['se_mc'],"median beta",slope(ptm),E['primary_D3_CDMD']['E2']['median']['beta'])
out['E2']={"beta_mean":b0,"se_jk":se,"beta_med":slope(ptm)}
# 3b mechanism
M=E['mechanism_exploratory']; print(list(M.keys()))
for key,cell,soma in [("rad_thick_l40|CDMD","vox_rad_thick_l40_D3","vox_sph_R6_D3"),("small_soma|CDMD","vox_small_soma_D3","vox_sph_R4_D3")]:
    g=meta(cell)["info"]["geometry"]; fp=g["V_process_um3"]/g["V_um3"]
    Sm=(1-fp)*arr(soma,"S_powder")+fp*arr("vox_caps_iso_D3","S_powder")
    mm=fit(vox(Sm).mean(0)); cc=fit(vox(arr(cell,"S_powder")).mean(0))
    jm=[];
    for i in range(16):
        jm.append(fit(np.delete(vox(Sm),i,0).mean(0))["lnV_mean"]-fit(np.delete(vox(arr(cell,"S_powder")),i,0).mean(0))["lnV_mean"])
    jm=np.array(jm); sej=float(np.sqrt(15/16*((jm-jm.mean())**2).sum()))
    L=M[key]
    print(key,"fp",fp,L['f_p'],"mix",mm['lnV_mean']-LN,L['mix_lnV'],"cell",cc['lnV_mean']-LN,L['cell_lnV'],"diff",cc['lnV_mean']-mm['lnV_mean'],L['cell_minus_mix'],"SE",sej,L['cell_minus_mix_se'],"chi2",mm['chi2_min'],L['mix_chi2'],"dchi2k0",mm['dchi2_k0'],L['mix_dchi2_k0'],"kmed",mm['k_med'],L['mix_k_med'])
    out[key]={"fp":fp,"mix":mm['lnV_mean'],"cell":cc['lnV_mean'],"diff":cc['lnV_mean']-mm['lnV_mean'],"se":sej,"chi2":mm['chi2_min']}
json.dump(out,open(ROOT+"/stage2/audit/step2_audit.json","w"),indent=1,default=float)
