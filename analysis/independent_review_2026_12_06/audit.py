"""Re-score saved predictions and phantom fits. Run from Custom_MADI with python -B.

Uses the original paired banks, comparator loader and shell interpolation.
Does not run simulations, train surrogates, or modify source data.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "neuropil_waveform_pilot/realdata"))
import run_joint18_transfer as j


def transfer():
    pairs = j.load_all_pairs()
    tab = pd.read_csv(j.OUT / "joint18_transfer_4way_race.csv")
    tab = tab[tab["mode"] == "a_fixed"].set_index(["model","pair_id"])
    libs = [j.pas.Lib(j.WORK / f"lib_{name}_allb_rhoV2x.npz")
            for name in ("d8_D19-49", "d6_D13-30")]
    a, b = libs
    for attr in ("rho","V","kio","vi","q"):
        assert np.array_equal(getattr(a,attr),getattr(b,attr))
    z = np.load(j.BANK_PATH)
    r = z["theta"][:,2].astype(float)
    models = [
        ("Voronoi_MADI", [a.signals(j.SH_CDMD),b.signals(j.SH_C2)],a.V,
         {"original":a.q, "log_rho_log_V":a.q/(a.V*a.rho)}),
        ("Neuropil_5D",[z["S_cdmd"].astype(float),z["S_c2"].astype(float)],
         4*np.pi*r**3/3000, {"original":np.ones(len(r)),"flat_V":r**2,"log_V":1/r})]
    rows = []
    for model, X, V, priors in models:
        for p in pairs:
            y = [p["y_cdmd"],p["y_c2"]]
            err = lambda v,w: np.sum(((v-w)/j.SIGMA_M)**2,axis=-1)
            E = [err(v,w) for v,w in zip(X,y)]
            old = tab.loc[model,p["pair_id"]]
            assert np.isclose(np.min(E[0]+E[1]),old.chi2_joint_18,atol=1e-6)
            for name, prior in priors.items():
                for s, direction in enumerate(["CDMDtoC2","C2toCDMD"]):
                    t = 1-s
                    diff = E[s]-E[s].min()
                    weights = prior*np.exp(-0.5*diff)
                    weights /= weights.sum()
                    idx = np.argmin(E[s])
                    prediction = weights @ X[t]
                    pp = err(prediction, y[t])
                    keep = [1,2,4,5,6,7,8]  # omit selection shells on target only
                    assert np.isclose(E[t][idx],old["chi2_tr_"+direction],atol=1e-6)
                    if name=="original":
                        assert np.isclose(weights@V,old["post_V_"+["CDMD","C2"][s]],atol=1e-6)
                        if model=="Neuropil_5D":
                            assert np.isclose(pp,old["chi2_tr_PP_"+direction],atol=1e-6)
                    rows.append(dict(pair=p["pair_id"],model=model,prior=name,direction=direction,
                        minimax_regret=np.minimum.reduce(np.maximum(diff,E[t]-E[t].min())),
                        tight_corner_mass=weights[(a.vi>=.95)&(a.V<=.4)].sum() if model=="Voronoi_MADI" else np.nan,
                        copy_Q=err(y[s],y[t]),target_min_Q=E[t].min(),plugin_Q=E[t][idx],
                        pp_Q=pp,pp_excess=pp-E[t].min(),source_V_mean=weights@V,
                        copy_other7_Q=err(y[s][keep],y[t][keep]),
                        pp_other7_Q=err(prediction[keep],y[t][keep]),
                        source_V_sd=np.sqrt(weights@((V-weights@V)**2)),
                        source_prior_V_mean=prior@V/prior.sum(),
                        source_best_V=V[idx],oracle_target_Q_at_source_plus_1=E[t][diff<=1].min(),
                        oracle_target_Q_at_source_plus_4=E[t][diff<=4].min()))
    pd.DataFrame(rows).to_csv(here/"transfer.csv",index=False)


def phantoms():
    d = pd.read_csv(here.parent / "post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv")
    rows = []
    for mode,df in d.groupby("mode"):
        assert len(df)==1024
        time = df.R_s_um**2/(2*df.D_i_um2_ms)
        high = df.phi_soma>=0.8
        sets = {"all":df,"phi>=0.8":df[high],"high_fast":df[high & (time<=13)],
                "high_slow":df[high & (time>13)]}
        for lo in range(10):
            sets[f"decile{lo}"]=df[(df.phi_soma>=lo/10)&(df.phi_soma<(lo+1)/10)]
        for label,g in sets.items():
            k = 1000*g.kappa_m_um_ms*(3*g.phi_soma/g.R_s_um+4*(1-g.phi_soma))
            for pref in ["","post_"]:
                v1,v2 = g[pref+"V_CDMD"],g[pref+"V_C2"]
                for tol in [1.1,1.2,1.25,1.5]:
                    inside = lambda z: z.between(.8 if tol==1.2 else 1/tol,tol)
                    stable = inside(v2/v1)
                    close = inside(v1/g.V_sphere_true_pL)&inside(v2/g.V_sphere_true_pL)
                    rows.append(dict(mode=mode,subset=label,n=len(g),estimator=pref or "best",
                        factor=tol,median_ratio=(v2/v1).median(),stable=stable.sum(),
                        both_close=close.sum(),stable_and_both_close=(stable&close).sum(),
                        k_label_abs_difference_cdmd=np.median(abs(g[pref+"kio_CDMD"]-k)),
                        k_label_abs_difference_c2=np.median(abs(g[pref+"kio_C2"]-k))))
    pd.DataFrame(rows).to_csv(here/"phantoms.csv", index=False)


def within():
    a = j.pas.Lib(j.WORK / "lib_d8_D19-49_allb_rhoV2x.npz")
    X = a.signals(j.SH_CDMD)
    rows = []
    def add(group,sub,roi,y,cov=None):
        if not np.all(np.isfinite(y)):
            return
        e = ((X-y)/j.SIGMA_M)**2
        q,r = e[:,:5].sum(1),e[:,5:].sum(1)
        u,v = q-q.min(),r-r.min()
        m = np.min(np.maximum(u,v))
        def mass(source,target):
            weight=a.q*np.exp(-source/2)
            return weight[target<=4].sum()/weight.sum()
        proxy = np.nan
        if cov is not None:
            regrets=[]
            for block in [slice(0,5),slice(5,9)]:
                L=np.linalg.cholesky(cov[block,block])
                loss=np.sum(((X[:,block]-y[block]) @ np.linalg.inv(L).T)**2,axis=1)
                regrets.append(loss-loss.min())
            proxy=np.maximum(*regrets).min()
        assert (u+v).min()/2-1e-8 <= m <= (u+v).min()+1e-8
        rows.append(dict(group=group,subject=sub,roi=roi,C=y[6]-1.4*y[3]+.4*y[4],
            q19=q.min(),q49=r.min(),joint=(q+r).min(),joint_penalty=(u+v).min(),
            minimax_regret=m,proxy_minimax=proxy, excess19to49=v[u.argmin()],excess49to19=u[v.argmin()],
            mass19to49=mass(u,v),mass49to19=mass(v,u)))
    cov=np.load(j.P11_DIR/"subject_noise_covariances.npz")["covariance"]
    for path in sorted(j.P11_DIR.glob("sub-*_roi_a8_fullmeans.npz")):
        z = np.load(path)
        np.testing.assert_equal(z["triples"][:,1:],j.SH_CDMD)
        for i,(roi,y) in enumerate(zip(z["region_names"],z["means"])):
            add("P11",path.name[:7],roi,y.astype(float),cov[int(path.name[4:7])-1,i])
    d = here.parent/"phisoma_transect_validation"
    z = np.load(d/"work/cdmd_roi_signals.npz")
    np.testing.assert_equal(z["shells_b"],j.B_ALL)
    for key in ["real_ses01","real_ses02","mag_raw_ses01","mag_rice_ses01"]:
        for sub,arr in zip(z[key+"__subs"],z[key+"__mean_S9"]):
            for roi,y in zip(z["roi_names"],arr[:,0,:]):
                add(key,sub,roi,y.astype(float))
    pd.DataFrame(rows).to_csv(here/"within.csv",index=False)
    t=pd.read_csv(d/"tables/voronoi_crosswindow_12roi.csv")
    t=t[(t.cdmd_group=="CDMD_real_ses01")&(t["mode"]=="B2_shared")&(t.hist_rank>=4)]
    out=[]
    for erode,g in t[t.erode.isin([0,1])].groupby("erode"):
        g=g.dropna(subset=["post_V_ratio"])
        for omit in ["none",*g.roi_name]:
            x=g[g.roi_name!=omit]
            out.append(dict(erode=erode,omit=omit,n=len(x),rho=x.hist_rank.corr(x.post_V_ratio,method="spearman")))
    pd.DataFrame(out).to_csv(here/"rank.csv",index=False)


if __name__=="__main__":
    transfer()
    phantoms()
    within()
