from replay import *
from s04_expB import wquant
def run():
    base=D.S[:,[D.kidx(k) for k in rates]][:,:,p.cols]
    low,high=[np.load(c.RESULTS/f'source_aux_{t}.npz')['grid'][entry[:,[D.kidx(k) for k in rates]]] for t in [19,49]]
    results=[]
    for label,repl in [('original',{}),('long500',{1:high[:,:,1]}),('both500',{0:low[:,:,1],1:high[:,:,1]})]:
        S=base.copy()
        for k,v in repl.items():S[:,:,k]=v
        S=S/sd
        shift=np.zeros_like(S)
        for r in rows:
            g=r['geoms']
            if len(g)<2:continue
            a=np.linspace(.5,-.5,len(g))
            shift[g]=abs(a[:,None,None])*(S[g[np.arange(len(g))+np.sign(a).astype(int)]]-S[g])
        cuts={}
        for test,target in [('node',S),('move',S+shift)]:
            y=target[:,:,None]+z[...,p.cols]
            d=distances(S,y)['segment']
            G=score(d)
            if test=='node':
                cuts['CAL']=cal(cases,G)
                worst=[]
                for (family,row,s),ix in cases.groupby(['family','row_V','stratum']).indices.items():
                    if family=='CAL' and s.startswith('null'):
                        w=cases.w.iloc[ix].to_numpy()
                        worst.append(wquant(abs(G[ix]).ravel(),np.repeat(w,200),.975))
                cuts['rows']=max(worst)
                # physical gate to calibrate per entire stratum on high signal subset, unconditional here
                cuts['chi']=15.50731305586545
            for method,cut in cuts.items():
                for (family,s),ix in cases.groupby(['family','stratum']).indices.items():
                    sign=np.sign(cases.step.iloc[ix[0]])
                    avg=lambda x:np.average(x.mean(1),weights=cases.w.iloc[ix])
                    results.append([label,test,method,cut,family,s,avg(G[ix]*sign>cut) if sign else np.nan,avg(G[ix]*sign<-cut) if sign else np.nan,avg(abs(G[ix])>cut) if not sign else np.nan])
    df=pd.DataFrame(results,columns='design test calibration cut family stratum correct wrong false'.split())
    df.to_csv(here/'localcal.csv',index=False)
    print(df.query("family in ['EVAL','ADVERSE']").groupby(['design','test','calibration','cut','family']).agg(dict(correct='min',false='max')).unstack().round(4).to_string())
if __name__=='__main__':run()
