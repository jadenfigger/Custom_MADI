"""Numerical unit/synthetic smoke checks; NOT real CHARMED or registration validation."""
import numpy as np
from diffusion import CHARMED, maps, tensor_maps
from parcel import aggregate

def main():
    rng=np.random.default_rng(1222)
    b=np.repeat([0]+CHARMED,[13,20,20,30,61,61,61]); g=rng.normal(size=(len(b),3)); g/=np.linalg.norm(g,axis=1)[:,None]; g[b==0]=0
    md=.0008; mk=.7
    # DKI expansion only valid on the low b subset; high b uses separate known decay.
    signal=np.exp(-b*md+(b*md)**2*mk/6); signal[b>2400]=np.exp(-b[b>2400]*.0005)
    data=np.broadcast_to(signal,(3,3,3,len(b))).astype(np.float32).copy()*100
    out,ix=maps(data,b,CHARMED)
    expected=np.log(signal[b==6000][0])-np.log(signal[b==2400][0]); assert np.allclose(out['H'],expected,atol=1e-6)
    t=tensor_maps(data,b,g,np.ones((3,3,3),bool)); assert np.allclose(t['MK'],mk,atol=1e-4)
    gaussian=np.broadcast_to(np.exp(-b*md),(3,3,3,len(b))).astype(np.float32).copy()*100
    t0=tensor_maps(gaussian,b,g,np.ones((3,3,3),bool)); assert np.all(t0['FA']<1e-5); assert np.allclose(t0['MD'],md,atol=1e-8)
    f=np.ones((3,3,3)); gm=f*.85; w=f*.1; c=f*.05
    result=aggregate(out,f,gm,w,c,.7); assert np.isclose(result['H'],expected,atol=1e-6); assert result['effective_voxels']==27
    result=aggregate(out,f,gm,w,c,.9); assert np.isnan(result['H']) and result['effective_voxels']==0
    try: maps(data,b+100,CHARMED)
    except ValueError: pass
    else: raise AssertionError('Unexpected shells not rejected')
    print('Synthetic CHARMED shell counts, H, DTI FA, DKI MK, parcel weighting, no-support and malformed-shell guards: PASS')

if __name__=='__main__': main()
