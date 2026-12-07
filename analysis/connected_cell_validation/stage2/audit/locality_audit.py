from common import *
from scipy.stats import beta
out={}
def cp_ucb(k,n):
    if k==0: return 1-0.05**(1/n)
    return float(beta.ppf(0.95,k+1,n-k))
D_LIST=["d1","d3","d7p5","d15","d30","d60"]; DV={"d1":1,"d3":3,"d7p5":7.5,"d15":15,"d30":30,"d60":60}
viol=[]; maxdiff=0
for var in ["extent","connectivity"]:
  for Dn in ["D2","D3"]:
    for d in D_LIST:
      r=f"loc_{var}_{d}_{Dn}"
      enc=arr(r,"enc_count"); nw=arr(r,"n_walkers"); dS=arr(r,"dS_powder")
      SA=arr(r,"S_powder_A"); SB=arr(r,"S_powder_B")
      maxdiff=max(maxdiff,float(np.abs(dS-(SA-SB)).max()))
      k=enc.sum(0); n=nw.sum()
      Pe=k/n; ucb=np.array([cp_ucb(int(a),int(n)) for a in k])
      mean=dS.mean(0); se=dS.std(0,ddof=1)/np.sqrt(16)
      v=np.abs(mean)-2*ucb[:,None]-3*se
      nv=int((v>0).sum()); 
      if nv: viol.append((r,nv))
      ent={"Penc":Pe.tolist(),"ucb95":ucb.tolist(),"n_viol_all_pairs_b":nv,"worst_margin":float(v.max())}
      # also ratio |dS|/(2 Pe)
      with np.errstate(divide="ignore",invalid="ignore"):
        ent["max_absdS_over_2Penc_per_pair"]=(np.abs(mean).max(1)/(2*Pe)).tolist()
      for p in U.PROTOCOLS:
        ix=idx9(p); m=np.array([mean[a,b] for a,b in ix]); s=np.array([se[a,b] for a,b in ix])
        ent[p]={"max_abs_dS9":float(np.abs(m).max()),"max_abs_dS9_over_SE":float((np.abs(m)/s).max()) if (s>0).all() else None}
      out[r]=ent
out["_check_dS_equals_SA_minus_SB_maxabsdiff"]=maxdiff
out["_violations"]=viol
# smallest d at which max|dS|<sigma/5
thr=U.SIGMA_M/5; out["_thr"]=thr
res={}
for var in ["extent","connectivity"]:
  for Dn in ["D2","D3"]:
    for p in U.PROTOCOLS:
      row={d:out[f"loc_{var}_{d}_{Dn}"][p]["max_abs_dS9"] for d in D_LIST}
      ok=[DV[d] for d in D_LIST if row[d]<thr]
      # also smallest d beyond which all larger are below
      tail=None
      for i,d in enumerate(D_LIST):
        if all(row[x]<thr for x in D_LIST[i:]): tail=DV[d]; break
      res[f"{var}_{Dn}_{p}"]={"max_abs_dS9_by_d":row,"smallest_d_below":(min(ok) if ok else None),"smallest_d_all_larger_below":tail}
out["_summary"]=res
# power check at d=1
pw={}
for var in ["extent","connectivity"]:
  for Dn in ["D2","D3"]:
    r=f"loc_{var}_d1_{Dn}"; dS=arr(r,"dS_powder"); mean=dS.mean(0); se=dS.std(0,ddof=1)/np.sqrt(16)
    pw[r]={p:float(max(abs(mean[a,b])/se[a,b] for a,b in idx9(p))) for p in ["CDMD","C2"]}
out["_power_d1_max_absdS_over_SE_nine_shells"]=pw
# identity violations
out["_identity_violations_total"]=int(sum(arr(f"loc_{v}_{d}_{Dn}","identity_violations").sum() for v in ["extent","connectivity"] for d in D_LIST for Dn in ["D2","D3"]))
json.dump(out,open(ROOT+"/stage2/audit/locality_audit.json","w"),indent=1)
print("maxdiff dS vs SA-SB",maxdiff); print("violations",viol); print("identity",out["_identity_violations_total"])
for k,v in res.items(): print(k,v["smallest_d_below"],v["smallest_d_all_larger_below"],{d:round(x,5) for d,x in v["max_abs_dS9_by_d"].items()})
print("thr",thr); print(json.dumps(pw))
for r in ["loc_extent_d1_D3","loc_extent_d60_D3","loc_connectivity_d1_D3","loc_connectivity_d60_D3"]:
    print(r,np.round(out[r]["Penc"],5),np.round(out[r]["ucb95"],6))
