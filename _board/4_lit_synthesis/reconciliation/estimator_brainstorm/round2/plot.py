from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr,ndtri
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#94A3B8','axes.labelcolor':'#1E3447','text.color':'#162D43','xtick.color':'#405568','ytick.color':'#405568'})
f,(ax,b)=plt.subplots(1,2,figsize=(12,5.25))
f.subplots_adjust(left=.075,bottom=.22,top=.77,right=.97,wspace=.29)
f.text(.074,.922,'What changes when geometry can move?',weight='bold',fontsize=18)
f.text(.074,.85,'A 60 to 70 s⁻¹ step at the Phase 1 precision. The two experiments use different populations.',fontsize=11)
d=pd.read_csv(root/'mobility.csv').query("constraint=='none' and duration==200 and tv<=.30")
for k,name,c in [('middle','0.4–4 pL, packing 0.4–0.9','#007D78'),('local','1.1–4 pL, packing 0.5–0.9','#44468C')]:
 t=d[d.window==k];ax.plot(100*t.tv,100*ndtr(t.gap-ndtri(.95)),marker='o',color=c,label=name,linewidth=2)
ax.set(xlabel='Allowed redistribution of baseline signal (%)',ylabel='Upper bound on correct increases (%)',ylim=(0,106),xlim=(-.5,30.5))
ax.legend(frameon=False,loc='lower left',fontsize=9)
ax.set_title('A   Hardest unresolved mixture',loc='left',weight='bold',pad=10)
ax.axhline(80,color='#A55727',ls='--',lw=1.3)
ax.annotate('55.3%',(5,55.28),xytext=(1,38),color='#007D78',weight='bold',arrowprops=dict(arrowstyle='-',color='#007D78'))
z=pd.read_csv(root/'localcal.csv').query("design=='long500' and test=='move' and calibration!='chi'")
x=np.arange(2)
for i,(family,color) in enumerate([('EVAL','#007D78'),('ADVERSE','#44468C')]):
 y=z[z.family==family].groupby('calibration').agg({'correct':'min','false':'max'}).loc[['CAL','rows']]
 for j,(v,name) in enumerate(zip([y.correct,y.false],['Correct','False'])):
    h=x+(i-.5)*.33
    if j==0:
        b.bar(h,100*v,width=.29,color=color,label=family)
        for x0,y0 in zip(h,v):b.text(x0,y0*100+1,f'{100*y0:.1f}%',ha='center',fontsize=9)
    else:
        b.scatter(h,100*v,s=52,marker='D',color='#E38146',edgecolor='white',zorder=4)
        for x0,y0 in zip(h,v):b.text(x0,100*y0+4.5,f'{100*y0:.1f}%',ha='center',fontsize=9,color='white',weight='bold')
b.set(xticks=x,xticklabels=['Pooled calibration','Worst row calibration'],ylim=(-3,104),ylabel='Worst stratum (%)',xlim=(-.6,1.6))
b.set_title('B   Off-grid four-shell decisions',loc='left',weight='bold',pad=10)
b.scatter([],[],color='#E38146',marker='D',label='False calls')
b.legend(frameon=False,ncol=3,loc='upper center',fontsize=8.8)
for a in [ax,b]:a.set_axisbelow(True);a.grid(axis='y',alpha=.22)
f.text(.075,.078,'A   Each dot permits a new rival across 22,364 settings. Lines guide the eye. The dashed line marks 80%.',fontsize=9)
f.text(.075,.036,'B   Bars show minimum correct calls. Diamonds show maximum false calls. Each cutoff uses calibration rows only.',fontsize=9)
f.savefig(root/'tradeoffs.png',dpi=160)
