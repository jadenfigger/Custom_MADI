from graded import solve
import sys,time
case=[(2,0,1.5),(3,.04,1.5)][int(sys.argv[1])]
for h in [.5,.25,.125,.0625,.03125]:
    t=time.time()
    for s in solve(case,['A','B',2],h,.05):
        print(h,s,time.time()-t,flush=True)
