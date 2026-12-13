from physics import echo
from time import perf_counter
import sys
case=[(2,0,1.5),(3,.04,1.5)][int(sys.argv[1])]
for h,dt in [(.5,.05),(.25,.05),(.125,.05),(.125,.2),(.125,.1),(.0625,.05)]:
    for k in ['A','B',2]:
        t=perf_counter()
        print(case,h,dt,k,echo(case,(k,'x',3),h,dt),perf_counter()-t,flush=True)
