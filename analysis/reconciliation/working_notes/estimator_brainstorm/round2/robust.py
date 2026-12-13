from testq import *
def compare():
    E,t=subset()
    j=[3,4,31,35,59,79,103,111]
    rec=[]
    for key in ['small','adverse']:
        a=dom(key)
        s=E[a][:,:,:,j]/(.005*np.sqrt(64/24))
        A,B,C=[x.mean(2) for x in np.split(s,[10,20],axis=2)]
        for tag,X in [('mean',(A+B)/2),('union',np.concatenate([A,B])),('robust',np.concatenate([v*r for r in [.99,1,1.01] for v in [near(A,a),near(B,a)]]))]:
            w=design(X,True)
            if not abs(w).any(): print('infeasible',key,tag);continue
            st,n,sig,op=evaluate(X,w,True)
            cut=(n+st)/2
            for name,x in [('fit',X),('check',C),('neighbor',near(C,a)),('scale',C*1.01),('shell',C*(1+np.eye(8)[0]*.01)),('allmix',challenge(C))]:
                z,h,g,o=evaluate(x,w,True)
                # fixed-cut criterion, use a very large N as inf sentinel
                def calc(z,h,g,o):
                    if min(z-cut,cut-h)<=0:return np.inf
                    def need(q,d):return np.ceil(q*((g+np.sqrt(g*g+2*o*d))/d)**2)
                    return max(need(np.log(40),cut-h),need(np.log(5),z-cut))
                rec.append([key,tag,cut,name,z,h,g,calc(z,h,g,o),*simu(x,w,1024,cut,102)])
            np.savetxt(here/f'{key}_{tag}.txt',w)
    table=pd.DataFrame(rec,columns='window train cut case step null sigma fixedN MC_correct MC_false'.split())
    table.to_csv(here/'robust.csv',index=False)
    print(table.round(4).to_string(index=False))
if __name__=='__main__':compare()
