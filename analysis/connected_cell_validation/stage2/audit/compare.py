import os,glob,sys
sys.argv=['x']
exec(open('fit_audit.py').read().split("out={}")[0])
D=ROOT+'/stage2/out/fits/'
rows=[]
for f in sorted(glob.glob(D+'*__CDMD__CDMD__primary.npz')):
    r=os.path.basename(f).split('__')[0]
    if r not in Z.files and f"{r}__meta_json" not in Z.files: continue
    z=np.load(f,allow_pickle=True)
    Sp=arr(r,"S_powder"); S9=vox(Sp); m=fit(S9.mean(0))
    jm=np.array([fit(np.delete(S9,i,0).mean(0))["lnV_mean"] for i in range(16)]); se=float(np.sqrt(15/16*((jm-jm.mean())**2).sum()))
    leadjk=z['lnV_mean'][1:17]; lse=float(np.sqrt(15/16*((leadjk-leadjk.mean())**2).sum()))
    row={"run":r}
    for k in ['lnV_med','lnV_mean','chi2_min','k_q025','k_med','k_q975','dchi2_k0']:
        row[k]=(float(z[k][0]),m[k])
    row["jkse"]=(lse,se); rows.append(row)
    print(r,{k:(round(v[0],5),round(v[1],5)) for k,v in row.items() if k!='run'}, "nrows",len(z['lnV_mean']))
json.dump(rows,open(ROOT+"/stage2/audit/compare_available.json","w"),indent=1)
