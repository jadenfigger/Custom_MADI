"""Re-score existing production signals. Run python -B from the Custom_MADI root.
Uses the original banks and shell definitions. No production files are changed.
The last sensitivity bound uses the reverse triangle inequality in standardized
signal space. It protects the best fit against a fixed volume-band competitor,
without modeling uncertainty in the library or in extracellular construction.
"""
from pathlib import Path
import os, sys, hashlib, json
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, pandas as pd
p=Path("analysis/connected_cell_validation")
sys.path.insert(0,str(p/"stage2"))
import fitlib as F
out=p/"stage2/out"
returnfile=p/"sol_returns/ccv_return.tar.gz"
assert hashlib.file_digest(open(returnfile,"rb"),"sha256").hexdigest()==json.loads((out/"check_returns.json").read_text())["archive_sha256"]
z=np.load(p/"sol_returns/unpacked/out/ccv_v1_merged.npz")
dest=Path(__file__).resolve().parent
records=[]
for proto in ["CDMD","C2"]:
    lib=F.PasBank(proto)
    sh=F.protocol_shells(proto)
    X=lib.signals(sh)
    rows=[]
    joint={}
    d=pd.read_csv(next((out/"tables").glob("cells_*D3_"+proto+".csv")))
    for r in d.itertuples():
        a=np.load(out/"fits"/(r.run_id+"__"+proto+"__"+proto+"__primary.npz"))
        arr=z[r.run_id+"__S_powder"]
        y=np.array([.8*np.mean(arr[:,i,j],dtype=float)+.2*np.exp(-3*b/1000) for _,_,b,i,j in sh])
        np.testing.assert_allclose(y,a["signal"][0],atol=1e-9)
        Q=(((X-y)/F.shell_sigma())**2).sum(1)
        q=Q-Q.min()
        w=lib.q*np.exp(-q/2);w/=w.sum()
        geo=np.exp(w@np.log(lib.V))
        np.testing.assert_allclose([geo,Q.min(),w@lib.kio],[r.V_app_mean_pL,r.chi2_min,r.k_mean],rtol=6e-6,atol=1e-6)
        hits=((a["dchi2_k0"][17:]>3.84)&(a["k_q025"][17:]>0)).sum()
        assert hits==round(200*r.noise_spurious_frac)
        acc=abs(np.log(lib.V/r.V_cell_pL))<=np.log(1.25)
        joint[r.morph]=q
        connected=not r.morph.startswith(('sph','cap'))
        if r.morph.startswith("cap_"):
            # The returned total includes all disconnected pieces. No whole-cell truth test.
            tQ=np.nan
        else:
            tQ=Q[acc].min()
        records.append(dict(timing=proto,cell=r.morph,connected=connected,
            V_total_pl=r.V_cell_pL, V_soma_pl=r.V_soma_pL, f_process=r.f_p,
            V_geomean=geo,V_mean=w@lib.V,k_med=r.k_med,k_mean=w@lib.kio,
            vi_mean=w@lib.vi,rho_mean_million_per_ul=w@lib.rho,kV_mean_pl_s=w@(lib.kio*lib.V),
            Q_min=Q.min(),Q_volume_band=tQ,delta_Q_k0=Q[lib.kio==0].min()-Q.min(),
            min_scaled_rms_perturbation=(np.sqrt(tQ)-np.sqrt(Q.min()))/6,
            positive_k_calls_of_200=hits))
        rows.append([r.morph,geo,w@lib.V,w@lib.vi,w@lib.rho,w@(lib.kio*lib.V),tQ-Q.min(),tQ,hits])
    print(proto)
    print(pd.DataFrame(rows,columns=["morph","geo","mean","vi","rho","kV","pen","lossV","hits"]).round(3).to_string(index=False))
    for x,y in [('rad_thick_l40','cap_thick_l40'),('rad_thin','cap_thin')]:
        for name,val in [("k",lib.kio),("V",lib.V)]:
            # allow fine differences in realized V by binning within ~1% in log V
            t=pd.DataFrame(dict(key=val if name=="k" else np.round(np.log(val),2),x=joint[x],y=joint[y]))
            print(x,name,t.groupby("key").min().sum(axis=1).min())
df=pd.DataFrame(records)
df.to_csv(dest/"rescore.csv",index=False)
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,3,figsize=(11,3.8))
fig.subplots_adjust(wspace=.4,left=.07,right=.98,bottom=.23,top=.78)
for j,(k,title) in enumerate(zip(["V_mean","rho_mean_million_per_ul","k_mean"],["Volume (pL)","Density (million cells/µL)","Efflux rate (s⁻¹)"])):
    x=ax[j]
    for i,pr in enumerate(["CDMD","C2"]):
        a=df[(df.timing==pr)&df.cell.str.startswith("rad_thick_l")].sort_values("V_total_pl")
        L=a.cell.str.extract(r"(\d+)$")[0].astype(int)
        tru=[a.V_total_pl,.8/a.V_total_pl,np.zeros(len(a))][j]
        if i==0:x.plot(L,tru,"k--",lw=1.8,label="Simulated truth")
        x.plot(L,a[k],["o-","s-"][i],color=["#176895","#bf572a"][i],ms=4.5,lw=1.6,label=pr+" timing")
    x.set_xscale("log",base=2)
    x.set_xticks(L,labels=L)
    x.set_title(title,fontsize=12,pad=8)
    x.set_ylim(bottom=0 if j!=2 else -1)
    x.set_xlabel("Process length (µm)")
fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,loc="upper center",ncol=3)
fig.text(.07,.026,"Six processes, fixed soma, 80% intracellular fraction. Model estimates are posterior means. Exploratory results.",fontsize=9)
fig.savefig(dest/"length_series.png",dpi=155)
