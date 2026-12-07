from common import *
import re
Zk=[k for k in Z.files if k.endswith("__meta_json")]
runs=sorted(k.split("__")[0] for k in Zk)
res={}
# e1 equilibrium fraction
print("== soma_occ")
worst=0
for r in runs:
    if not r.startswith(("vox_","conv_")): continue
    m=meta(r)["info"]; g=m.get("geometry")
    if g is None: continue
    so=arr(r,"soma_occ").astype(float); nw=arr(r,"n_walkers").astype(float)
    f=so/nw[:,None]; ftrue=g["V_soma_um3"]/g["V_um3"]
    mean=f.mean(0); n=nw.sum(); se=np.sqrt(ftrue*(1-ftrue)/n)
    z=(mean-ftrue)/se; zb=(mean-ftrue)/(f.std(0,ddof=1)/4+1e-300)
    res[r]={"ftrue":ftrue,"max_abs_z_binom":float(np.abs(z).max()),"max_abs_z_batch":float(np.abs(zb).max()),"maxdev":float(np.abs(mean-ftrue).max())}
    worst=max(worst,np.abs(z).max())
    print(r,round(ftrue,4),"maxdev",round(np.abs(mean-ftrue).max(),5),"z",np.round(np.abs(z).max(),2),"zbatch",np.round(np.abs(zb).max(),2), "V_soma>0" ,g["V_soma_um3"])
print("worst z",worst)
# e2 closed form volume radial
print("== radial volume closed form")
from scipy import integrate
def cap_vol_outside_soma(R,r,d0,L,n=200001):
    # capsule axis along x from x=d0 to L(tip), hemispherical cap at the end? test both: cylinder to tip + hemisphere beyond
    pass
# Monte Carlo-free: numerical integration over axial coordinate t of the disc area outside soma
def vol_radial(R,r,d0,tip,n_p,cap="none"):
    # capsule: segment from axial d0 to tip along axis, radius r, with hemispherical caps (capsule); axial position measured from soma centre
    # cross-section at axial coordinate x (distance from centre along axis), radial coordinate rho<=r_eff(x)
    # volume outside sphere: integrate over x: area of disc minus area inside sphere
    def area(x):
        if x< d0 - r and False: return 0
        # radius of capsule at axial position x: cylinder part d0<=x<=tip -> r; hemisphere beyond each end
        if d0<=x<=tip: rr=r
        elif tip<x<=tip+r: rr=np.sqrt(max(r*r-(x-tip)**2,0))
        elif d0-r<=x<d0: rr=np.sqrt(max(r*r-(d0-x)**2,0))
        else: return 0
        # part inside the sphere: rho^2 + x^2 < R^2 -> rho< sqrt(R^2-x^2)
        rs2=R*R-x*x
        inside = np.pi*min(rr*rr, max(rs2,0))
        return np.pi*rr*rr-inside
    xs=np.linspace(d0-r,tip+r,400001); a=np.array([area(x) for x in xs])
    return np.trapz(a,xs)
for l in [10,20,40,80,160]:
    r=f"vox_rad_thick_l{l}_D3"; g=meta(r)["info"]["geometry"]; ex=g["exact"]
    R=g["R_s"]; rp=g["process_radius_um"]; d0=g["d0"]; tip=g["tip_axial_um"]; npr=g["morph"]["n_p"]
    Vs=4/3*np.pi*R**3
    # ownership: capsule ends. variant a: capsule from d0 to tip with hemispherical cap beyond tip, inner end at d0 (hemisphere inside soma)
    vp=vol_radial(R,rp,d0,tip,npr)
    tot=Vs+npr*vp
    print(r,"V_meta",round(g["V_um3"],3),"closed",round(tot,3),"rel",round((tot-g["V_um3"])/g["V_um3"],6),"Vproc_meta",round(g["V_process_um3"],3),"Vproc_closed",round(npr*vp,3),"d0",round(d0,4),"tip",tip,"estimator",g["estimator"])
    res[r+"_vol"]={"meta":g["V_um3"],"closed":tot}
# e3 b=0 and powder vs arithmetic
print("== b=0, powder vs arithmetic")
cols0=U.b_col(0.0)
mx=0;mxa=0;worstr=None
cnt=0
for r in runs:
    if not r.startswith(("vox_","conv_","lat_")): continue
    P=arr(r,"S_powder"); b0=P[:,:,cols0]
    dev=np.abs(b0-1).max(); mx=max(mx,dev)
    C=arr(r,"S_dir_cos").astype(float); ar=C.mean(-1)  # (nb,8,32)
    sh=idx9("CDMD")+idx9("C2")
    d=np.array([np.abs(ar[:,a,b].mean(0)-P[:,a,b].mean(0)) for a,b in sh]).max()
    # exact vs arith difference across all b/pairs
    dall=np.abs(ar.mean(0)-P.mean(0)).max()
    if d>mxa: mxa=d; worstr=r
    res.setdefault(r,{})["max_arith_minus_powder_9shells"]=float(d)
print("max |S(b=0)-1| over vox/conv/lat",mx,"max |arith64-exact| nine shells (CDMD+C2) over runs",mxa,worstr,"thr",U.SIGMA_M/5)
# S_dir_cos b0 
r="vox_rad_thick_l40_D3"; C=arr(r,"S_dir_cos").astype(float); print("dir_cos b0 dev",np.abs(C[:,:,cols0,:]-1).max())
# monotone sanity: S vs b and pair, thick l40
P=arr(r,"S_powder").mean(0); print("S thick l40 pair0 first 8 b",np.round(P[0,:8],4),"pair1",np.round(P[1,:8],4))
# free-diffusion bound: S must exceed exp(-b D)? S_cell >= exp(-bD)
D=3.0; viol=0
for r in runs:
    if r.startswith("vox_") and r.endswith("D3"):
        Pm=arr(r,"S_powder").mean(0)
        for pi in range(8):
            lo=np.exp(-U.B_COLUMNS/1000*D)
            if (Pm[pi]<lo-1e-3).any(): viol+=1; print("below free-diffusion bound",r,pi)
print("below-free-diffusion bound count",viol)
# M2 vs S at small b check: -ln S ~ b*M2 ... skip
# units: D2 runs check
print([ (r, meta(r)["run"]["D"]) for r in runs if r.endswith("_D2")][:2])
# ts_ms consistency
print({meta(r)["info"].get("ts_ms") for r in runs if r.startswith("vox_")})
json.dump(res,open(ROOT+"/stage2/audit/adversarial_audit.json","w"),indent=1,default=float)
