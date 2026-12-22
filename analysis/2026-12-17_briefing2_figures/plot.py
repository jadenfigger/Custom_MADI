"""Rebuild the five figures. Run with python -B plot.py. No participant image access."""
import os, tempfile
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
cache=tempfile.TemporaryDirectory()
os.environ.update(MPLCONFIGDIR=cache.name,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import csv,json,itertools
from scipy.stats import spearmanr,kendalltau
from scipy.special import ndtr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
# All plot inputs below are stored outputs or deterministic calculations.
analysis=ROOT/'analysis'
audit=analysis/'2026-12-14_cdmd_estimator_audit_v2'
recon=analysis/'reconciliation'
def lines(p):
    return p.read_text(encoding='utf-8-sig').splitlines()
def table(p):
    return list(csv.DictReader(lines(p)))
def corr(x,y):
    return spearmanr(x,y).statistic
def dif(x):
    i,j=np.triu_indices(len(x),1)
    return x[i]-x[j]
def opp(x,y):
    return int((dif(x)*dif(y)<0).sum())

# Published-to-project summary tables only. Align by person, never by row order.
first=table(analysis/'cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv')
repeat=table(analysis/'cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv')
regs=['cortical_GM','caudate','hippocampus','putamen','cerebellar_cortex']
names=['Cerebral cortex','Caudate','Hippocampus','Putamen','Cerebellar cortex']
arms=['A1_D19','A2_D49']
def extract(rows,region,visit):
    result=[]
    for arm in arms:
        sub={x['sub']:[float(x.get('mean_kio') or x['kio']),float(x.get('mean_V') or x['V'])] for x in rows
             if x['region']==region and x['arm']==arm and x.get('ses','ses-01')==visit}
        result.append(sub)
    assert result[0].keys()==result[1].keys()
    ids=sorted(result[0])
    return ids,np.array([[a[i] for i in ids] for a in result])
ids,T=extract(first,regs[0],'ses-01')
repids,Re=extract(repeat,regs[0],'ses-02')
A=T[:,:,0]; B=Re[:,:,0]; R=A[:,[ids.index(i) for i in repids]]
assert A.shape==(2,14) and B.shape==(2,7)
margin=1.96*np.sqrt(np.mean((R-B)**2,axis=1))
gaps=np.array([dif(x) for x in A])
reverse=gaps.prod(0)<0
large=(abs(gaps)>margin[:,None]).all(0)
loo=[opp(*np.delete(A,i,axis=1)) for i in range(len(ids))]
print('Human: opposite %d/%d, margins'% (reverse.sum(),len(reverse)),margin.round(4),'above both',sum(large&reverse),sum(large),'LOO',min(loo),max(loo),'Kendall',kendalltau(*A,method='exact'))
print('Repeat same/cross:',[opp(R[i],B[j]) for i,j in [(0,0),(1,1),(0,1),(1,0)]])
vol=[]; metrics=[];counts=[]
for reg in regs:
    key,t=extract(first,reg,'ses-01')
    assert key==ids
    (k1,k2),(v1,v2)=t.transpose(2,0,1)
    vol.append(np.median(v1))
    metrics.append([corr(v1,v2),corr(k1,v1),corr(k2,v2),corr(k1,k2)])
    counts.append(opp(k1,k2))
    print(reg,round(vol[-1],4),np.round(metrics[-1],3),counts[-1])
metrics=np.array(metrics)

# Local derived grids. Only load the small metadata vectors and stored ensemble subset.
r=recon/'phase1_dictionary_screen/results'
d=np.load(ROOT/'data/libraries/madi_dense_universal_remediated.npz')
V,p,k,w,rho,nV,nR=[d[t] for t in ('Vs','vis','kios','weights','rhos','nominal_Vs','nominal_rhos')]
idx=np.flatnonzero((k==60)&(p>=.68)&(p<=.72));idx=idx[np.argsort(V[idx])]
sel=(p>=.4)&(p<=.99)
shells=[2500,4500,6000]
cols=[list(d['b_values']).index(x) for x in shells]
S=[]; SE=[]
for tm in (19,49):
    with np.load(r/f'source_aux_{tm}.npz') as a:
        assert np.allclose(a['kios'],k,equal_nan=True)
        S.append(a['grid'][:,cols].astype(float))
        SE.append(a['se'][:,cols].astype(float))
assert np.all(np.isfinite(k[sel])) and not d['is_free_water'][sel].any()
width=.010934
def fit(X,y,sd=width):
 D=((y[:,None,:]-X[sel])**2).sum(2)
 W=np.exp(-D/(2*sd**2))*w[sel]
 return W@k[sel]/W.sum(1)
center=idx[np.argmin(abs(nV[idx]-.955))]
near=np.ones(len(k),bool)
for x in [nR,nV,k]:
 u=np.unique(x);i=np.searchsorted(u,x[center]);near&=np.isin(x,u[i-1:i+2])
assert near.sum()==27
z=np.c_[np.log(nV[near])/.5,p[near]/.1,k[near]/20]
Y=np.hstack(S); orig=np.flatnonzero(np.flatnonzero(near)==center)[0]
J=np.linalg.lstsq(z-z[orig],Y[near]-Y[center],rcond=None)[0].T
sv=[]; weak=[]; cos=[]
for Q in (J[:3],J[3:],J):
    _,l,h=np.linalg.svd(Q,full_matrices=False)
    sv.append(l); weak.append(h[-1]*np.sign(h[-1,1]))
    pack,rate=Q[:,1:].T
    cos.append(pack@rate/np.linalg.norm(pack)/np.linalg.norm(rate))
    proj=rate-Q[:,:2]@np.linalg.lstsq(Q[:,:2],rate,rcond=None)[0]
    print('SVD',l.round(7),'condition %.1f'%(l[0]/l[-1]),'weak',weak[-1].round(4),'cos %.5f, residual/10 %.6f'%(cos[-1],np.linalg.norm(proj)/2))
sv=np.array(sv);weak=np.array(weak)
curve=np.array([fit(X,X[idx]) for X in S])
volume=nV[idx]
mask=(volume>=.45)&(volume<=3)
window=idx[mask]
peak=np.argmax(np.where(mask,curve[0],-np.inf))
trough=np.argmin(np.where(mask,curve[0],np.inf))
crest=volume[peak]
print('Volume, K19, K49:',np.c_[volume[mask],curve[:,mask].T].round(4).tolist())

# Independent Gaussian input errors, deterministic linear propagation.
# Expected ranks from pairwise normal tails. With independent arms, expected
# Spearman uses their product and the fixed untied rank variance.
def expected_rank(X,se):
    y=X[window]; err=np.sqrt(2)*se[window]
    prob=np.exp(-np.sum((X[sel]-y[:,None,:])**2,2)/(2*width**2))*w[sel]
    prob/=prob.sum(1,keepdims=True)
    m=prob@k[sel]
    grad=(prob*(k[sel]-m[:,None]))@X[sel]/width**2
    var=np.sum((grad*err)**2,axis=1)
    rank=.5+ndtr((m[:,None]-m)/np.sqrt(var[:,None]+var)).sum(1)
    return rank,np.sqrt(var)
expect,noise_sd=map(np.array,zip(*(expected_rank(x,e) for x,e in zip(S,SE))))
n=len(window); noisy=np.prod(expect-(n+1)/2,axis=0).sum()/(n*(n*n-1)/12)
# Preserved ensemble halves, two different timing pairs. Order is generator, library.
ensemble=d['ensemble_means_subset']
pairs=list(zip(d['ensemble_subset_pair_deltas'],d['ensemble_subset_pair_Deltas']))
bs=list(d['ensemble_subset_b_values'])
split=[]
for pair in [(5,15),(20,50)]:
    c=[pairs.index(pair)*len(bs)+bs.index(x) for x in shells]
    g,l=[block.mean(1,dtype=float) for block in np.split(ensemble[:,:,c],2,axis=1)]
    split.append([fit(l,g[window]),fit(g,l[window])])
split=np.array(split); del ensemble
d.close()
print('Native rho %.5f, expected linearized %.5f, split %.5f, swapped %.5f'%(corr(*curve[:,mask]),noisy,corr(*split[:,0]),corr(*split[:,1])))
print('Split endpoints',split[:,0,[0,-1]].round(3),'propagated SD',noise_sd.round(3))

# Native perturbations and the stored human responses.
pred=[]
for lo,hi in [(.5,2),(.1,.35)]:
    ii=np.flatnonzero((nV>=lo)&(nV<=hi)&(k==60)&(p>=.6)&(p<=.85))
    pred.append([[np.median(fit(x,x[ii]+q)-fit(x,x[ii])) for q in np.eye(3)*.001] for x in S])
    print('Native perturbations n=%d'%len(ii),np.round(pred[-1],4))
pred=np.array(pred)
def shapley(cf):
    ans=np.zeros(3)
    for order in itertools.permutations(range(3)):
        j=0
        for i in order:
            nxt=j+(4,2,1)[i]
            ans[i]+=(cf[nxt]-cf[j])/6
            j=nxt
    assert np.isclose(ans.sum(),cf[7]-cf[0])
    return ans
human=np.zeros((2,2,3,len(ids))); phi=np.zeros((2,3,len(ids),3))
ri=json.loads((audit/'config/audit_config.json').read_text())['stored_region_index']
for j,person in enumerate(ids):
    for u,arm in enumerate(arms):
        for part,reg,channels in [('A/perturb',0,[2]),('B/perturb_cortex',0,[0,1]),('B/perturb_controls',1,[0,1,2])]:
            with np.load(audit/'raw'/part/f'{person}_ses-01_{arm}.npz') as z:
                m=z['means'][z['region']==ri[regs[-reg]],:,0]
                rates=np.median(m,axis=0)
                if not reg:
                    scheme=list(z['schemes']).index('w0.02_zero')
                    cf=np.median(z['cf'][:,scheme],axis=0)
                for c in channels:
                    pos=list(z['states']).index(['s0','s1','hiB'][c]+'_add+0.001')
                    human[reg,u,c,j]=rates[pos]-rates[0]
                    if not reg:
                        phi[u,c,j]=shapley(cf[pos-1])
                        assert np.isclose(phi[u,c,j].sum(),human[reg,u,c,j],atol=1e-6)
obs=np.median(human,axis=-1); matches=(obs*pred>0).sum((1,2))
print('Human response',obs.round(5),'sign matches',matches,'cerebellar A1 high positives',sum(human[1,0,2]>0))
print('Cortical Shapley medians P, pi, mu',np.median(phi,axis=2).round(3))

# Independent reconstruction from saved variant estimates, never re-fit.
variants=['V0','V1','V2','V3','V4','V4s','V4u']
scores=np.empty((len(variants),2,len(ids)))
invalid=0
for j,person in enumerate(ids):
    for u,arm in enumerate(arms):
        with np.load(audit/'raw/B/variants'/f'{person}_ses-01_{arm}.npz') as z:
            for i,key in enumerate(variants):
                x=z[next(t for t in z.files if t.startswith(key+'_'))][:,0]
                scores[i,u,j]=np.median(x)
                if key=='V4':
                    bad=~np.isfinite(x)
                    assert np.array_equal(bad,z['s0_mag']<=0)
                    invalid+=bad.any()
pairs_valid=[]; flips=[]
for key,x in zip(variants,scores):
    y=x[:,np.isfinite(x).all(0)]
    pairs_valid.append(len(dif(y[0])))
    flips.append(opp(*y))
    print(key,flips[-1],pairs_valid[-1],'rho %.4f'%corr(*y))
print('Invalid V4 scan-arms',invalid)
blind=lines(recon/'audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt')
false=np.array([[float(next(t for t in blind if t.strip().startswith(arm+' '+key+'_') and ' geometry ' in t and '@' not in t).split()[-1]) for key in variants[:4]] for arm in arms])
calc=[x.split() for x in lines(recon/'audits/reconciliation_2026-12/verify_N_output.txt') if x.strip()]
bounds=np.array([list(map(float,q[5:7])) for q in calc[:2]])
upper=np.array([float(q[1]) for q in calc[3:] if len(q)==2])
assert np.all((bounds>0)&(bounds<1)) and np.all(bounds[:,0]<bounds[:,1])
assert upper.size==37 and calc[1][0]=='SIX'
aux=json.loads((analysis/'sandbox/2026-12-16_inversion-directions/out/nearest_orig.json').read_text())
auxcos=np.median([t['cos']['pack_rho+1'] for t in aux if 'pack_rho+1' in t['cos']])
print('Blind geometry false gaps',false,'n16',bounds,'n64 maximum',upper.max(),'sandbox cosine',auxcos)

# Figure style. All geometry is vector-based, including the markers.
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'madi-20261217','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#b5c4ca',
    'xtick.major.size':3,'ytick.major.size':3,'xtick.labelsize':9,'ytick.labelsize':9,
    'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9})
ink='#122f43'; sub='#426071'; blue='#006c94'; orange='#ba4917'; teal='#08796b'
grey='#e1e9ec'; light='#edf4f5'; purple='#684894'
mpl.rcParams.update(dict(zip(['text.color','axes.labelcolor','xtick.color','ytick.color'],[ink,ink,sub,sub])))
def label(x,y,s,sz=10,col=ink,bold=False,ha='left'):
    return fig.text(x,y,s,fontsize=sz,color=col,fontweight='bold' if bold else 'normal',ha=ha,va='center')
def start(num,title,descr):
    global fig
    fig=plt.figure(figsize=(10.6,6.55),facecolor='white')
    label(.045,.943,num+'   '+title,16,ink,True)
    label(.045,.888,descr,10.3,sub)
def panel(x,y,s):
    label(x,y,s,11,ink,True)
def axes(x,y,w0,h,grid='y'):
    ax=fig.add_axes([x,y,w0,h])
    if grid: ax.grid(axis=grid,color=grey,lw=.65)
    return ax
def finish(stem,note):
    fig.add_artist(mpl.lines.Line2D([.045,.955],[.091,.091],color=grey,transform=fig.transFigure))
    label(.045,.048,note,9,sub)
    for suffix in ('png','pdf','svg'):
        meta={'Date':None} if suffix=='svg' else ({'CreationDate':None} if suffix=='pdf' else {})
        fig.savefig(OUT/(stem+'.'+suffix),dpi=400,metadata=meta)
    plt.close(fig)
def dots(ax,x,y,col,limits,ticks):
    ax.plot(limits,limits,'--',lw=1,c='#8b9fa8')
    ax.scatter(x,y,s=37,c=col,edgecolor='white',linewidth=.7,zorder=4)
    ax.set(xlim=limits,ylim=limits,xticks=ticks,yticks=ticks)
    ax.set_aspect('equal')
    ax.text(.30 if col==teal else .055,.94,'ρ = %+.3f'%corr(x,y),transform=ax.transAxes,va='top',weight='bold',color=col)
start('1','Cortical rankings repeat within each fit and reverse between fits',
      'CDMD   /   A1 uses 19 ms separation and A2 uses 49 ms. Each point is one participant’s median cortical score.')
for i,(x,y,col,title) in enumerate([(R[0],B[0],blue,'A   A1 repeat'),(R[1],B[1],orange,'B   A2 repeat'),(A[0],A[1],teal,'C   Across fits')]):
    left=.075+.313*i
    panel(left,.808,title+'  ·  n = '+str(len(x)))
    ax=axes(left,.382,.248,.399,'both')
    dots(ax,x,y,col,(54,66.6),[55,60,65])
    ax.set_xlabel(('A2' if i==1 else 'A1')+' first visit (s⁻¹)')
    ax.set_ylabel(['A1 repeat','A2 repeat','A2 first visit'][i]+' (s⁻¹)')
    label(left+.124,.255,f'{opp(x,y)} of {len(dif(x))} pairs reversed',10.8,col,True,'center')
panel(.048,.181,'D   Across visits')
label(.25,.181,'A1 first vs A2 repeat    %d / %d      •      A2 first vs A1 repeat    %d / %d'%(opp(R[0],B[1]),len(dif(R[0])),opp(R[1],B[0]),len(dif(R[0]))))
label(.048,.126,'Repeat margins   A1 %.2f and A2 %.2f s⁻¹. Of %d pairs exceeding both margins, %d reversed.'%(*margin,sum(large),sum(large&reverse)),10,sub)
finish('Fig1_reproducibility','Audited human observations  •  Dashed lines show equality. ρ is Spearman correlation. Pairs share people. Shells and direction counts differ.')

start('2','Two diffusion times can yield opposite rankings at a fixed rate',
      'Native Monte Carlo grid   /   δ = 8 ms, b = 2500, 4500 and 6000 s/mm². No b-value interpolation.')
panel(.047,.81,'A   Local singular values')
aa=axes(.102,.497,.31,.26)
for s0,c0,t0,m0 in zip(sv,[blue,orange,teal],['19 ms','49 ms','Joint'],['o','s','^']):
    aa.plot([1,2,3],s0,marker=m0,color=c0,label=t0,lw=1.6,ms=5)
aa.set(yscale='log',xticks=[1,2,3],xticklabels=['First','Second','Third'],ylim=(8e-6,.19),ylabel='Signal change')
aa.legend(loc='lower left',handlelength=1.3,fontsize=8)
panel(.047,.395,'B   Weakest direction in parameter space')
def heat(ax,values,heads,rows):
    cmap=LinearSegmentedColormap.from_list('sign',[orange,'#fafafa',blue])
    for i,row in enumerate(values):
        for j,val in enumerate(row):
            ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,fc=cmap((val+1)/2)))
            ax.text(j,i,'%+.3f'%val,va='center',ha='center',fontsize=9.5,color='white' if abs(val)>.6 else ink,weight='bold')
    ax.set(xlim=(-.5,len(heads)-.5),ylim=(len(rows)-.5,-.5),xticks=range(len(heads)),xticklabels=heads,yticks=range(len(rows)),yticklabels=rows)
    ax.tick_params(length=0,pad=5);ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
heat(axes(.115,.151,.312,.166,None),weak,['ln V','Packing','Rate'],['19 ms','49 ms','Joint'])
panel(.492,.81,'C   Fixed rate, varying cell volume')
ax=axes(.555,.36,.398,.39)
ax.axvspan(volume[peak],volume[trough],color=light)
ax.axhline(k[center],color=sub,lw=1,ls='--')
for yy,cc,marker,txt in zip(curve,[blue,orange],['o','s'],['19 ms','49 ms']):
    ax.plot(volume,yy,marker=marker,color=cc,ms=4,lw=1.7,label=txt)
ax.annotate('%.3f pL'%crest,(crest,curve[0,peak]),(.15,84),arrowprops=dict(arrowstyle='-',color=blue),color=blue,weight='bold')
ax.set(xscale='log',xlim=(.063,70),ylim=(34,89),xlabel='Nominal volume V (pL, log scale)',ylabel='Estimated rate (s⁻¹)')
ax.set_xticks([.1,.5,1,3,10,50],['0.1','0.5','1','3','10','50'])
ax.legend(loc='lower right')
label(.49,.246,'D   Ordering over %d geometries in the shaded range'%n,10.6,ink,True)
label(.49,.195,'Native ρ = %.3f      Independent errors  E[ρ] ≈ %.3f'%(corr(*curve[:,mask]),noisy),9.5)
label(.49,.147,'Split halves  ρ = %.3f     Swapped  ρ = %.3f'%(corr(*split[:,0]),corr(*split[:,1])),9.5)
finish('Fig2_native_grid','Analytical check  •  Dashed line at 60 s⁻¹. Packing 0.68–0.72 along the curve. Split halves use different pulse timings. Weak vectors face positive packing.')
start('3','The association between apparent size and rate changes by region',
      'CDMD   /   Each correlation compares 14 people. The left panel places the regional A1 median on the simulated volume axis.')
panel(.046,.804,'A   Apparent volume vs native crest')
panel(.495,.804,'B   Regional Spearman correlations')
ax=axes(.187,.276,.248,.422,'x')
ax.axvline(crest,color=purple,ls='--',lw=1.3)
ax.scatter(vol,range(5),c=teal,s=40,zorder=3)
for j,val in enumerate(vol):
    ax.text(val+.046 if val>=crest else val-.03,j,ha='left' if val>=crest else 'right',s='%.3f'%val,va='center',fontsize=9,weight='bold',color=teal)
ax.set(ylim=(4.5,-.5),yticks=np.arange(5),yticklabels=names,xlim=(.09,1.22),xticks=[.1,.3,.5,.7,.9,1.1],xlabel='A1 apparent volume (pL)')
ax.tick_params(axis='y',length=0,pad=8)
ax.spines['left'].set_visible(False)
ax.text(crest,-.67,'%.3f pL'%crest,color=purple,ha='center',weight='bold',fontsize=9)
heat(axes(.492,.276,.398,.422,None),metrics,['V₁ vs V₂','K₁ vs V₁','K₂ vs V₂','K₁ vs K₂'],['']*5)
label(.925,.728,'Flips',9,sub,True,'center')
for j,num in enumerate(counts):label(.925,.698-(j+.5)*.422/5,'%d/%d'%(num,len(reverse)),9,ink,False,'center')
label(.05,.14,'Cerebellar cortex has a positive A1 rate–volume association. Its cross-arm rate association remains weakly negative.',10,ink,True)
finish('Fig3_regions','Descriptive regional analysis  •  K = fitted outward rate, V = apparent cell volume. Subscripts indicate fit. Flips count opposite rate orderings.')

start('4','Shell sensitivity differs between cerebral and cerebellar cortex',
      'Response to adding 0.001 of baseline to one shell at a time. Each group runs from low to high b within its own acquisition.')
for j,(region,band) in enumerate([('Cerebral cortex','0.50–2.00 pL'),('Cerebellar cortex','0.10–0.35 pL')]):
    left=.083+j*.488
    panel(left-.035,.807,'AB'[j]+'   '+region+'   ·   %d/6 signs match'%matches[j])
    ax=axes(left,.488,.37,.272)
    xx=np.array([0,1,2,3.7,4.7,5.7])
    ax.axhline(0,color=sub,lw=1)
    ax.axvline(2.85,color=grey,lw=1)
    ax.plot(xx[:,None]+np.linspace(-.12,.12,len(ids)),human[j].reshape(6,-1),'.',color='#97aab4',ms=3,alpha=.72)
    ax.scatter(xx,obs[j].ravel(),color=blue,s=34,label='Human median',zorder=4)
    ax.scatter(xx+.24,pred[j].ravel(),color=orange,s=37,marker='D',label='Grid  '+band,zorder=4)
    ax.set(xlim=(-.47,6.37),ylim=(-1.14,1.78),yticks=[-1,-.5,0,.5,1],xticks=xx+.1,xticklabels=['Low','Mid','High']*2)
    if not j:ax.set_ylabel('Rate change (s⁻¹)')
    ax.legend(ncol=2,loc='upper center',frameon=True,facecolor='white',edgecolor='none',fontsize=8,handletextpad=.25,columnspacing=.7,borderpad=.1)
    for x,t in [(1.1,'A1  ·  19 ms'),(4.8,'A2  ·  49 ms')]:ax.text(x,-1.72,t,fontsize=9,ha='center',weight='bold',clip_on=False)
    if j:
        ax.annotate('%.3f vs %.3f'%(obs[1,0,2],pred[1,0,2]),xy=(2.1,0),xytext=(.55,.66),arrowprops=dict(arrowstyle='-',color=sub),fontsize=8.5,color=ink)
panel(.047,.345,'C   Cerebral cortex   /   Shapley decomposition of the median response')
parts=np.stack([phi[:,:,:,:2].sum(-1),phi[:,:,:,2]],axis=3).mean(axis=2).reshape(6,2)
ax=axes(.088,.163,.855,.14)
xx=np.array([0,1,2,4,5,6])
ax.axhline(0,color=sub,lw=.8)
for j,(clr,txt) in enumerate([(teal,'Geometry'),(purple,'Rate within geometry')]):
    ax.bar(xx-.16+.32*j,parts[:,j],width=.3,color=clr,label=txt)
ax.set(xticks=xx,xticklabels=['A1 low','A1 mid','A1 high','A2 low','A2 mid','A2 high'],yticks=[-.5,0,.5,1],ylabel='ΔK (s⁻¹)',xlim=(-.5,6.52))
ax.legend(loc='upper right',ncol=2,fontsize=8.6)
finish('Fig4_perturbations','Audited perturbations  •  Grey dots are people. Orange diamonds are exploratory grid predictions. C shows mean contributions across people.')

start('5','Processing changes leave a large error under packing shifts',
      'Human rank reversals, fixed-rate simulation controls and theoretical decision bounds address different questions.')
panel(.045,.808,'A   Reversals out of 91   /   4,096 cortical voxels')
panel(.52,.808,'B   False gaps from packing alone')
for j in [0,1]:
    ax=axes(.089+.477*j,.536,.354,.215,'x')
    vals=np.array(flips[:4]) if not j else false[0]*100
    ax.barh(range(4),vals,color=blue if not j else orange,height=.55)
    ax.set(ylim=(3.55,-.6),yticks=range(4),yticklabels=variants[:4],xlim=(0,103 if not j else 121),xticks=[0,30,60,91] if not j else [0,25,50,75,100])
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    for i,val in enumerate(vals):ax.text(val+2,i,str(val) if not j else '%.1f%%'%val,va='center',fontsize=9,weight='bold')
    if j:ax.axvline(5,color=ink,lw=1.4,ls='--')
label(.045,.449,'V4 invalid   •   %d/%d finite pairs reversed. %d scan-arms failed.'%(flips[4],pairs_valid[4],invalid),9,ink,True)
label(.045,.407,'Class 2   •   V4s %d/%d    V4u %d/%d    (magnitude variants)'%(flips[5],pairs_valid[5],flips[6],pairs_valid[6]),9,sub)
label(.524,.449,'A1 shown. A2 was %.0f%% for all four variants.'%(100*false[1].max()),9,ink,True)
label(.524,.407,'Dashed line marks the 5% limit. Blind audit draws.',9,sub)
panel(.045,.337,'C   Two-time packing and rate sensitivity')
panel(.52,.337,'D   Worst-group correct calls   /   Calculation N')
ax=axes(.11,.164,.31,.134,None)
ax.set(xlim=(-1.02,.04),ylim=(-1.3,1.3),yticks=[.6,-.6],yticklabels=['Local','Grid'],xticks=[-1,-.75,-.5,-.25,0])
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
for val,y,c in zip([cos[-1],auxcos],[.6,-.6],[teal,purple]):
    ax.hlines(y,val,0,color=grey,lw=2);ax.plot(val,y,'o',color=c)
    ax.text(val+.05,y+.05,'cos θ = %.3f'%val,va='center',color=ink,fontsize=9,bbox=dict(fc='white',ec='none',pad=1))
ax=axes(.635,.164,.298,.134,'x')
ax.set(ylim=(2.6,-.55),xlim=(0,1),yticks=[0,1,2],yticklabels=['P, n = 16','SIX, n = 16','Best, n = 64'],xticks=[0,.25,.5,.75,1],xticklabels=['0','25','50','75','100%'])
ax.axvline(.8,ls='--',lw=1.3,color=ink)
for j,(lo,hi) in enumerate(bounds):
    ax.plot([lo,hi],[j,j],'-o',c=teal,ms=4,lw=2)
    ax.text(hi+.028,j,'%.2f%%'%(np.ceil(10000*hi)/100),va='center',fontsize=8.6)
ax.scatter(upper.max(),2,c=purple,marker='<',s=42)
ax.text(upper.max()-.03,2,'≤ %.2f%%'%(np.ceil(upper.max()*10000)/100),ha='right',va='center',fontsize=9)
finish('Fig5_limits','A–B   Audited controls     C   Local Jacobian and exploratory grid median     D   Internal bounds on 60 ↔ 70 s⁻¹ calls. Dashed line marks 80%.')
