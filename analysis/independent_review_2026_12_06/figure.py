"""Plot audit.py outputs with the existing fixed-amplitude SMEX point comparison."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent
t=pd.read_csv(p/'transfer.csv')
h=t[t.pair.str.startswith("H")]
o=h[h.prior.eq("original")]
w=pd.read_csv(p/'within.csv')
mpl.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10,
    "axes.titlesize":12,"axes.titlepad":12})
fig,axs=plt.subplots(2,2,figsize=(11.5,7.8))
fig.subplots_adjust(wspace=.37,hspace=.47,left=.09,right=.97,top=.93,bottom=.11)
dark="#252a30"
blue="#12668b"
ax,b,c,d=axs.flat
for i,(roi,col) in enumerate([("Cortical_GM_Mean",blue),("Cerebral_WM",dark)]):
    g=w[(w.roi==roi)&w.group.str.startswith('real')].pivot(index='subject',columns='group',values='C')
    for k,y in enumerate(g.to_numpy()):
        ax.plot(np.arange(2)+i*2.6+(k-6.5)*.022,y*100,'o-',ms=4,lw=.7,color=col,alpha=.72)
ax.axhline(0,color=".6",ls="--");ax.set_xticks([.5,3.1],["Cortex","Cerebral white matter"])
ax.set(xlabel="First scan (left) and rescan (right)",ylabel="Convexity contrast (% of baseline)")
ax.set_title("A   CDMD regional means",loc='left')
gs=[w[(w.group=='P11')&(w.roi=='cortical_GM')].minimax_regret,
    o[(o.model=='Voronoi_MADI')&(o.direction=='CDMDtoC2')].minimax_regret,
    o[(o.model=='Neuropil_5D')&(o.direction=='CDMDtoC2')].minimax_regret]
for x,g,col in zip([0,1,2],gs,[dark,dark,blue]):
    b.scatter(x+np.linspace(-.12,.12,len(g)),g,s=19,c=col,alpha=.8)
b.set_xticks(range(3),['CDMD cortex\nVoronoi','CDMD vs C2*\nVoronoi','CDMD vs C2*\nNeuropil'])
b.set(ylabel="Minimum shared tolerance in Q",ylim=(0,11),xlim=(-.4,2.4))
b.set_title("B   Can one parameter set fit both?",loc='left')
r=pd.read_csv(p.parent/'neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/joint18_transfer_4way_race.csv')
r=r[r.pair_id.str.startswith('H')&r['mode'].eq('a_fixed')&r.model.eq('SMEX')]
for i,(di,lab,col,mark) in enumerate(zip(['CDMDtoC2','C2toCDMD'],['CDMD → C2','C2 → CDMD'],[dark,blue],['o','s'])):
    g=o[o.direction==di]
    yy=[g.copy_Q.median(),r['chi2_tr_'+di].median(),g[g.model=='Neuropil_5D'].pp_Q.median(),g[g.model=='Voronoi_MADI'].pp_Q.median()]
    c.scatter(np.arange(4)+(-.09 if i==0 else .09),yy,marker=mark,c=col,label=lab,s=37)
c.set_xticks(range(4),['Copy','SMEX\nbest fit','Neuropil\naverage','Voronoi\naverage'])
c.set(yscale='log',ylim=(2,60),ylabel='Median target Q (log scale)',xlim=(-.42,3.42))
c.set_yticks([2,5,10,20,50],['2','5','10','20','50']);c.legend(frameon=False,loc="upper left")
c.set_title("C   Prediction across datasets*",loc='left')
z=h[h.model=='Neuropil_5D'].pivot(index=['pair','prior'],columns='direction',values='source_V_mean')
y=(z.C2toCDMD/z.CDMDtoC2).unstack()[['log_V','original','flat_V']]
for row in y.to_numpy():
    d.plot(range(3),row,'o-',ms=4,lw=.8,color=blue,alpha=.65)
d.axhline(1,color='.6',ls='--')
d.set_xticks(range(3),['Log volume','Radius','Volume'])
d.set(xlabel='Quantity given a uniform prior',ylabel='C2 / CDMD mean soma volume')
d.set_title("D   Changing only the neuropil prior*",loc='left')
fig.text(.09,.015,"* Seven dependent comparisons of signal-selected voxels. All model scores use fixed amplitude.",fontsize=9)
fig.savefig(p/"evidence.png",dpi=170)
