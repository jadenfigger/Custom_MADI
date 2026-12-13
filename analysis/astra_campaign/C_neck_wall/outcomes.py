from pathlib import Path
import csv,json,time
import numpy as np
from scipy.stats import norm
from scipy.spatial.distance import pdist,squareform
from design import C,rng,arms
from production import test,panels,collect,vector,audit,root,sdlist
from physics import depletion
from artifacts import write,atomic,sha
from itertools import product

def wilson(x,n):
    z=norm.isf(C['wilson_tail'])
    p=x/n
    c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [c-d,c+d]

def evaluate(pred,threshold,key,reps=5000):
    n=pred.shape[1]
    fail=pred[...,0].astype(bool)
    P=np.array(test)[:,1]
    err=np.where(fail,10,125*abs(pred[...,2]-P[:,None,None]))
    mae=err.mean(1).mean(0)
    calls=np.where(fail,(P==0)[:,None,None],pred[...,5]>threshold)
    means=np.zeros((reps,3))
    for i in range(20):
        for j in range(0,reps,100):
            ids=np.array([rng('bootstrap',key,i,t).integers(n,size=n) for t in range(j,min(j+100,reps))])
            means[j:j+len(ids)]+=err[i,ids].mean(1)/20
    out=dict(mae=mae,fail=fail.mean((0,1)),n=n,threshold=threshold,cases=[],gain=[],interval=[])
    passed=True
    contradicted=False
    undefined=False
    for j,target in [(0,.1),(2,0)]:
        if mae[j]==0 or np.any(means[:,j]==0):
            out['gain'].append(None)
            out['interval'].append(None)
            undefined=True
            continue
        gain=1-mae[1]/mae[j]
        lo,hi=np.quantile(1-means[:,1]/means[:,j],[.0125,.9875])
        out['gain'].append(gain)
        out['interval'].append([lo,hi])
        passed &= lo>target
        contradicted |= hi<target
    for i,p in enumerate(P):
        k=calls[i].sum(0)
        lo,hi=wilson(k[1],n)
        if p==0:
            passed &= hi<=.05
            contradicted |= lo>.05
        elif p>=.03:
            passed &= lo>=.80
            contradicted |= hi<.8
        out['cases'].append(dict(case=test[i],mae=err[i].mean(0),calls=k,AB_interval=[lo,hi],
                                 failures=fail[i].sum(0),ties=pred[i,:, :,15].sum(0),
                                 censored=pred[i,:,:,10:13].sum(0)))
    out['decision']='inconclusive' if undefined else 'contradicted' if contradicted else 'supported' if passed and max(out['fail'])<=.01 else 'inconclusive'
    return out

def null(sd):
    d=np.array([np.diff(rng('null',sd,i).normal(0,sd,2))[0] for i in range(2000)])
    return dict(variance=d.var(ddof=1),expected=2*sd**2,band=np.quantile(d,[.025,.975]))

def analyze(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(exist_ok=False,parents=True)
    thresholds=json.loads((root/'thresholds.json').read_text())
    out={}
    with (folder/'strata.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel','width_um','P_um_ms','D_um2_ms','arm','n','mae_per_s','positive','failed','ambiguous','bound_P'])
        for name,stage,sd,n,count in panels():
            if stage=='cal': continue
            cut=thresholds['calDense' if name=='dense' else 'cal'+str(sdlist.index(sd))]
            data=collect(name,n,count)
            out[name]=evaluate(data,cut,name if name in ('quiet','loud','shift') else 'primary')
            for c in out[name]['cases']:
                for j,arm in enumerate(arms):
                    w.writerow([name,*c['case'],arm,n,c['mae'][j],c['calls'][j],c['failures'][j],c['ties'][j],c['censored'][j,1]])
    main=out['primary']
    unstable=[k for k in ['plus','minus','refit','dense'] if out[k]['decision']!='supported' and
              (k!='dense' or any(g is None or g<=0 for g in out[k]['gain']))]
    if unstable and main['decision']=='supported': main['decision']='inconclusive'
    signals=np.stack([vector('test',i,40) for i in range(20)]).real
    distance=squareform(pdist(signals[:,:20]))+np.eye(20)*1e6
    pair=np.unravel_index(distance.argmin(),distance.shape)
    noise={str(sd):null(sd) for sd in sdlist}
    with (folder/'low.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','axis','observable','linear','quadratic','cubic','half_linear','half_quadratic','half_cubic','linear_change','quadratic_change'])
        for i,s in enumerate(signals):
            for axis,(a,b) in zip('xy',s[20:].reshape(2,2,5).transpose(1,0,2)):
                good=min(*a,*b)>0
                y=np.log(a)-np.log(b) if good else a-b
                X=np.array(C['low'])[:,None]**[1,2,3]
                u,v=[np.linalg.lstsq(X[z],y[z],rcond=None)[0] for z in [slice(1,None),slice(None,-1)]]
                w.writerow([i,axis,'log' if good else 'raw',*u,*v,*abs(u-v)[:2]])
    fig,axes=plt.subplots(3,1,figsize=(8,7),sharex=True)
    for ax,sd in zip(axes,sdlist):
        ax.axhspan(*noise[str(sd)]['band'],color='.9')
        for j,label in enumerate(['x1','x3','y1','y3']):
            ax.plot(signals[:,12+j]-signals[:,16+j],'.',label=label)
        ax.set_ylabel(f'A-B / S0\nSD {sd}')
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel('Fixed case index')
    fig.tight_layout()
    fig.savefig(folder/'pairs.png')
    plt.close(fig)
    fig,ax=plt.subplots()
    for j,label in enumerate(arms):
        ax.plot(np.arange(20),[c['mae'][j] for c in main['cases']],'o-',label=label)
    ax.set(xlabel='Fixed case index',ylabel='Transport MAE (1/s)')
    ax.legend()
    fig.savefig(folder/'errors.png')
    plt.close(fig)
    with (folder/'depletion.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','time_ms','inside','outside','mixed_inside','out_per_s','reverse_per_s'])
        for i,(_,p,d) in enumerate(test):
            for t,(a,b) in zip([10,40,100],depletion(p,d,1/64).T):
                w.writerow([i,t,a,b,(2+np.exp(-3*p*t/8))/3,125*p,250*p])
    write(folder/'results.json',dict(panels=out,unstable=unstable,noise=noise,closest=pair,
          distance=distance[pair],audit=audit(),cost_seconds=sum(float(np.load(p)['seconds']) for p in root.glob('*.npz'))))

def report(folder,gate):
    r=json.loads((folder/'results.json').read_text())
    p=r['panels']['primary']
    bad=np.argmax([x['mae'][1] for x in p['cases']])
    rows=['|Panel|Draws/case|MAE D, AB, AA (1/s)|Gain vs D, AA|97.5% intervals|Decision|','|---|---:|---|---|---|---|']
    for k,v in r['panels'].items():
        rows.append(f"|{k}|{v['n']}|{np.round(v['mae'],5)}|{v['gain']}|{v['interval']}|{v['decision']}|")
    body=f"""# Neck and wall | {p['decision']}

Complete frozen design, 20 equally weighted cases per panel. Paired resampling conditions on those cases. Classification intervals cover the twelve designated strata simultaneously. The shifted panel is separate. Total recorded task seconds {r['cost_seconds']:.2f}.

"""+"\n".join(rows)+f"""

Worst AB case {bad}. Closest noiseless AB pair {r['closest']} with Euclidean distance {r['distance']}. Numerical and interpolation warnings {r['unstable']}. Maximum corner change {np.max(np.abs(r['audit'])):.6g}. Halving differences in low-b coefficients measure truncation sensitivity only. Sealed contrast alone cannot identify transport.

[Case denominators and calls](strata.csv) | [Intervals, calibration thresholds, numerical shifts and null variance](results.json) | [Low b](low.csv) | [Redistribution](depletion.csv) | [Verification]({gate}) | [Protocol](../../prereg.md) | [Replay](../../README.md)

![Errors](errors.png)

![Null bands](pairs.png)

Only this ideal 2D slit, matched relaxation, equal diffusivities, fixed noise and artificial waveforms were tested. Changing width changes reflector length. The imposed one-way law is synthetic. No inference to people or scanner feasibility follows. A discriminating follow-up would independently vary diffusivity contrast and aperture position.
"""
    atomic(folder/'final.md',body.encode())
