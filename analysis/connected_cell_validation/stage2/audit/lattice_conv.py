from common import *
from scipy.optimize import curve_fit
out={"lattice":{},"conv":{}}
col={n:i for i,n in enumerate(SC.LATTICE_TALLIES)}
for k in [0,10,30,60]:
    r=f"lat_k{k}_D3"; T=arr(r,"lattice_tallies").astype(float); m=meta(r)["info"]
    nw=arr(r,"n_walkers").astype(float)
    ts_ms=m["ts_ms"]
    kp=T[:,col["cross_out_accepted"]]/(T[:,col["steps_inside"]]*ts_ms)*1000
    ki=T[:,col["cross_in_accepted"]]/(T[:,col["steps_outside"]]*ts_ms)*1000
    e={"k_phys_mean":kp.mean(),"k_phys_SE":kp.std(ddof=1)/4,"k_true_s":m["k_true_s"],"k_eq5_label_s":m["k_eq5_label_s"],
       "ratio_Eq5_over_phys":(m["k_eq5_label_s"]/kp.mean()) if kp.mean()>0 else None,
       "k_phys_over_true":kp.mean()/m["k_true_s"] if k else None,
       "k_in_per_s_per_outside_walker":ki.mean(),
       "frac_inside_steps":float((T[:,col['steps_inside']]/(T[:,col['steps_inside']]+T[:,col['steps_outside']])).mean()),"vi_lattice":m["vi_lattice"],
       "p_cross":m["p_cross"],"double_cross_acc":float(T[:,col["double_cross_accepted"]].sum()),"cross_out_total":float(T[:,col["cross_out_accepted"]].sum()),
       "cross_in_total":float(T[:,col["cross_in_accepted"]].sum())}
    out["lattice"][r]={a:(float(b) if b is not None else None) for a,b in e.items()}
    print(r,{a:(round(b,5) if b is not None else None) for a,b in e.items()})
# G9
thr=U.SIGMA_M/5; cc={n:i for i,n in enumerate(SC.CELL_COUNTERS)}
for tag,base in [("thick_l40","rad_thick_l40"),("thin","rad_thin")]:
    runs=[(1.0,f"vox_{base}_D3" if tag=="thin" else "vox_rad_thick_l40_D3"),(0.5,f"conv_{base}_ts0p5_D3"),(0.25,f"conv_{base}_ts0p25_D3")]
    runs=[(t,r) for t,r in runs]
    S={};se={};tr={}
    for t,r in runs:
        P=arr(r,"S_powder"); S[t]=P.mean(0); se[t]=P.std(0,ddof=1)/4
        C=arr(r,"counters").astype(float); nw=arr(r,"n_walkers").astype(float)
        tr[t]=(C[:,cc["soma_to_process"]]/nw/57.0)  # per walker per ms
        print(tag,t,r,"ts_ms",meta(r)["info"]["ts_ms"],"s2p per walker per ms",tr[t].mean(),"SE",tr[t].std(ddof=1)/4,"p2s",(C[:,cc["process_to_soma"]]/nw/57).mean(),"props/walker",C[:,0].mean()/nw.mean())
    e={}
    for p in ["CDMD","C2"]:
        ix=idx9(p)
        d1=np.array([S[1.0][a,b]-S[0.25][a,b] for a,b in ix]); d5=np.array([S[0.5][a,b]-S[0.25][a,b] for a,b in ix])
        sec=np.array([np.hypot(se[1.0][a,b],se[0.25][a,b]) for a,b in ix])
        # extrapolation per shell: S0 + c ts^p
        ts=np.array([1.0,0.5,0.25]); ex=[];ps=[]
        for a,b in ix:
            y=np.array([S[t][a,b] for t in ts]); r_=(y[0]-y[1])/(y[1]-y[2]) if y[1]!=y[2] else np.nan
            # exact 3-point: ratio = (1-.5^p)/(.5^p-.25^p)=2^p
            if r_>0: pp=np.log2(r_); c=(y[0]-y[1])/(1-0.5**pp); s0=y[0]-c; ex.append(s0-y[0]); ps.append(pp)
            else: ex.append(np.nan); ps.append(np.nan)
        e[p]={"max|S1-S0.25|":float(np.abs(d1).max()),"max|S0.5-S0.25|":float(np.abs(d5).max()),"thr":thr,"max_SE_diff":float(sec.max()),
              "signed_S1_minus_S025":d1.tolist(),"extrap_S0_minus_S1":ex,"p":ps}
        print(tag,p,"max|S1-S.25|",np.abs(d1).max(),"max|S.5-S.25|",np.abs(d5).max(),"maxSE",sec.max(),"S1-S.25 signed",np.round(d1,5))
        print("   extrap S0-S1 (nan-med)",np.nanmedian(ex),"max abs",np.nanmax(np.abs(ex)),"p median",np.nanmedian(ps),"p",np.round(ps,2))
    e["s2p_per_walker_per_ms"]={str(t):[float(v.mean()),float(v.std(ddof=1)/4)] for t,v in tr.items()}
    out["conv"][tag]=e
json.dump(out,open(ROOT+"/stage2/audit/lattice_conv_audit.json","w"),indent=1,default=float)
