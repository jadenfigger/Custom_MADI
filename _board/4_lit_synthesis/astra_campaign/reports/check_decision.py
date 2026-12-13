"""Read-only development checks for decision record v2. Run python -B check_decision.py."""
import json
import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr
from check_ordering import ROOT, ARMS, SIGMA, read, subjects, regional, differences as diff

A = ((19, (2400, 4750, 6000)), (49, (2300, 4250, 6750)))
Z = 1.96


def counts(x, y, a=0, b=0):
    u, v = diff(x), diff(y)
    keep = (abs(u) > a) & (abs(v) > b)
    return int((keep & (u*v < 0)).sum()), int(keep.sum())


def sessions():
    prep = ROOT / "data/subjects/cdmd/derivatives/madi-prep"
    sets = {}
    for ses, n in [('ses-01', 14), ('ses-02', 7)]:
        for sub in subjects(n):
            d = prep / sub / ses / 'dwi'
            prefix = sub + '_' + ses + '_part-real_'
            for delta in [19, 49]:
                meta = json.loads((d / f'{prefix}acq-delta{delta}_desc-shellavg_dwi.json').read_text())
                volumes = {int(r['b_s_mm2']): r['n_directions_averaged'] for r in meta['shells_kept']}
                sets.setdefault(delta, set()).add((meta['b0']['n_volumes_averaged'], tuple(volumes.items())))
                for path in (d/'arms').glob(f'{prefix}arm-*_acq-delta{delta}_dwi.bval'):
                    arm = path.name.split('arm-')[1].split('_acq')[0]
                    bs = np.loadtxt(path).astype(int)
                    sets.setdefault((arm, delta), set()).add(tuple(map(int, bs[bs > 0])))
    for k, v in sets.items():
        print(k, v)


def human():
    f = read('pi_update/sd_region_medians_allrois_rhoV2x.csv')
    r = read('abstract/table1_retest_medians_rhoV2x.csv')
    arms = sorted({row['arm'] for row in f})
    x = regional(f, 'mean_kio', subjects(14), arms)
    y = regional([row for row in r if row['ses'] == 'ses-02'], 'kio', subjects(7), arms)
    err = y - x[:, :7]
    sw = np.sqrt(np.mean(err**2, axis=1)/2)
    sb = x.std(axis=1, ddof=1)
    m = Z*np.sqrt(2)*sw
    print('arm, median, SD14, repeat shift, wRMS, ratio, margin, discordance vs A8 and after both margins')
    for i, arm in enumerate(arms):
        print(arm, np.round([np.median(x[i]),sb[i],err[i].mean(),sw[i],sb[i]/sw[i],m[i]],4),
              counts(x[i],x[-1]),counts(x[i],x[-1],m[i],m[-1]))
    for u,v,ma,mb in [(x[0],x[1],m[0],m[1]),(x[0,:7],y[1],m[0],m[1]),
                      (x[1,:7],y[0],m[1],m[0]),(x[0,7:],x[1,7:],m[0],m[1])]:
        print('all, reference only, both, double margins', counts(u,v), counts(u,v,ma),
              counts(u,v,ma,mb), counts(u,v,2*ma,2*mb))
        loo = [spearmanr(np.delete(u,i),np.delete(v,i)).statistic for i in range(len(u))]
        print('LOO rho range',min(loo),max(loo))
    for i in range(7):
        margins = Z*np.sqrt(np.mean(np.delete(err,i,axis=1)**2,axis=1))
        print('omit repeat',i+1, 'margins',margins[:2].round(3),counts(x[0],x[1],*margins[:2]))


def fit(y, s, q, k, width):
    ll = np.log(q) - 0.5*np.sum(((y[:,None,None,:]-s)/width)**2,axis=-1)
    w = softmax(ll,axis=(1,2))
    p = w.sum(axis=2)
    mu = (softmax(ll,axis=2)*k).sum(axis=2)
    total = (p*mu).sum(axis=1)
    score = s[:,:,2]/np.broadcast_to(width,3)[2]**2
    slope = (w*(k-total[:,None,None])*score).sum(axis=(1,2))*0.001
    return p,mu,total,slope


def checks(suffix):
    z = np.load(ROOT/f'data/libraries/madi_cdmd_d8_D19-49{suffix}.npz')
    ok = (z['vis']>=.4)&(z['vis']<=.99)&~z['is_free_water']
    g,ix,n = np.unique(np.c_[z['nominal_rhos'][ok],z['nominal_Vs'][ok]],axis=0,
                       return_inverse=True,return_counts=True)
    assert np.all(n==51)
    order = np.argsort(ix.ravel())
    k,q,v = (z[name][ok][order].reshape(-1,51) for name in ['kios','weights','vis'])
    assert np.all(np.ptp(v,axis=1)==0)
    print('geometries and distinct realized fractions',len(g),np.unique(v).size)
    lib = z['vectors'][ok][order].reshape(*k.shape,-1)
    roi = np.load(ROOT/'analysis/phisoma_transect_validation/work/cdmd_roi_signals.npz')
    assert roi['roi_names'][8]=='Cortical_GM_Mean' and roi['erode_levels'][0]==0
    m = roi['real_ses01__median_S9'][:,8,0,:]
    def col(t,b):
        return int(z['n_b'])*np.flatnonzero(z['pair_Deltas']==t).item()+np.flatnonzero(z['b_values']==b).item()
    for t,_ in A:
        for _,bs in A:
            assert np.isfinite(lib[:,:,[col(t,b) for b in bs]]).all()
    inputs = []
    for t,bs in A:
        s = lib[:,:,[col(t,b) for b in bs]]
        j = [np.flatnonzero((roi['shells_delta']==t)&(roi['shells_b']==b)).item() for b in bs]
        inputs.append((m[:,j],s))
        print('floor, columns min and fraction of candidates retained',s.min(axis=(0,1)),np.mean((s>=.015).all(axis=2)))
    for sigma in [.001,.003,.005,.0075,SIGMA,.015,.02,'directions']:
        out = [fit(y,s,q,k, (.005*np.sqrt(64/np.array(d))) if sigma=='directions' else sigma)
               for (y,s),d in zip(inputs,[[64]*3,[32,64,64]])]
        print('proxy width',sigma,'opposite',counts(out[0][2],out[1][2]),
              'median slopes', [round(float(np.median(r[3])),4) for r in out],
              'positive n',[int(np.sum(r[3]>0)) for r in out])
    if suffix:
        return
    # Compare identical geometries across two rate entries, using noiseless data.
    for arm,(_,s) in zip(ARMS,inputs):
        for lo,hi in [(20,25),(50,60),(60,70),(70,80)]:
            change = []
            for rate in (lo,hi):
                assert np.all((k==rate).sum(axis=1)==1)
                change.append(np.concatenate([fit(batch,s,q,k,SIGMA)[2]
                                              for batch in np.array_split(s[k==rate],16)]))
            step = change[1]-change[0]
            print('all original',arm,lo,hi,'positive, tie, n, median step',
                  int(sum(step>0)),int(sum(step==0)),len(step),round(float(np.median(step)),4))
    # All supported original geometries at one nominal volume nearest 1 pL.
    V = g[np.argmin(abs(g[:,1]-1)),1]
    previous = None
    for rate in [60,70]:
        rows = (g[:,1,None]==V)&(k==rate)
        print('constant rate',rate,'nominal V',V, 'packing',v[rows].round(4))
        res = [fit(s[rows],s,q,k,SIGMA) for _,s in inputs]
        if previous is not None:
            for old,new in zip(previous,res):
                step = new[2]-old[2]
                print('true +10 at matched geometry, full estimator, positive n, min/median/max',
                      int(sum(step>0)),np.round(np.quantile(step,[0,.5,1]),3))
        previous = res
        # For each pair, use both arms of all *other* cases as the shared reference.
        pbar = (res[0][0]+res[1][0])/2
        i,j = np.triu_indices(len(pbar),1)
        ref = (pbar.sum(axis=0)-pbar[i]-pbar[j])/(len(pbar)-2)
        prior = q.sum(axis=1)/q.sum()
        for tag,d in [('full',[diff(r[2]) for r in res]),
                      ('fixed prior',[diff(r[1]@prior) for r in res]),
                      ('common',[np.sum(ref*(r[1][i]-r[1][j]),axis=1) for r in res])]:
            print(tag,'opposite',sum(d[0]*d[1]<0),'of',len(i),'tied',sum(d[0]*d[1]==0),
                  'median absolute false gap',[round(float(np.median(abs(a))),3) for a in d],
                  'opposed to packing',[int(sum(a*diff(v[rows])<0)) for a in d])


if __name__ == '__main__':
    sessions()
    human()
    checks('')
    checks('_rhoV2x')
