from pathlib import Path
p=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');s=(p/'beta_full.py').read_text();start=s.index('import itertools\nT=');end=s.index("Y=np.asarray(Y,dtype='float32')",start)
new='''xi,w=nm.legendre01(64);bs=np.array(bS+bL)/1000;DD=np.array([19.]*5+[49.]*4);rng=np.random.default_rng(20261205)
candidates=np.flatnonzero(ki==0);j=candidates[np.argmin(np.log(vs[candidates]/.815)**2+((vi[candidates]-.9)*4)**2)]
closed=np.r_[short[j],long[j]]
for label,tex in [('sticks',1e6),('smex_tex20',20.),('smex_tex30',30.),('smex_tex50',50.)]:
 y=nm.smex_signal(tex,2.,1.,.4,bs,DD,8.,xi,w,16)
 for rep in range(100):Y.append(y+rng.normal(0,.010934,9));meta.append((label,str(rep),'f=.4,Di=2,De=1'))
for rep in range(100):Y.append(closed+rng.normal(0,.010934,9));meta.append(('closed',str(rep),f'row={ids[j]},V={vs[j]},vi={vi[j]}'))
'''
s=s[:start]+new+s[end:];s=s.replace('beta_full_profiles_partial.csv','replicated_profiles_partial.csv').replace('beta_full_profiles.csv','replicated_profiles.csv').replace('beta_full_cases.csv','replicated_cases.csv');(p/'replicated.py').write_text(s)
