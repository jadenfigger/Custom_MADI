import json,sys
R=json.load(open(sys.argv[1])); f=lambda x:f"{x:+.4f}"
print("parcels",len(R["parcels"]),"excluded",R["excluded_parcels"])
for b,p in R["P1"].items(): print("P1",b,"r",round(p["mean_r"],3),"p",p["p"],"ci",[round(x,2) for x in p["ci95"]],"ses",round(p["group_ses_r"],3),"within",round(p["within_visit_r"],2),"btw",round(p["between_person_r"],2),"grand",f(p["grand_mean"]),p["grand_mean_each"],"sd",round(p["parcel_sd"],4))
for b,p in R["P2"].items():
    print("P2",b,p["answer"],"Q",f"{p['Q']['mean']:.2e}","p",round(p["Q"]["p_signflip"],4),{r:f(v["mean"]) for r,v in p["region_T"].items()})
    for c in ("S1-V1","S1-M1","V1-M1"): x=p[c];print("    ",c,f(x["mean"]),"ci975",[f(v) for v in x["ci975"]],"p",round(x["p_signflip"],4),x["class"],"mdd",round(x["mdd"],4),x["each"])
print("verdict",R["P1_verdict"]);print("survival",R["survival"])
for c,o in R["controls"].items():
    for b,x in o.items(): print(c,b,x if isinstance(x,str) else ("r",round(x["P1_r"],2),"p",round(x["P1_p"],4),"ses",round(x["group_ses_r"],2),"sd",round(x["parcel_sd"],4),"grand",f(x["grand_mean"]),"map_r",round(x["map_r_with_primary"],2),*[(k,f(x[k][0]),x[k][2][:5]) for k in ("S1-V1","S1-M1","V1-M1")],"Qp",round(x["Q_p"],3),x["answer"]))
for l,o in R["static"].items():
    for b,x in o.items(): print(l,b,"adjR2",round(x["adjR2_mean"],2),"resid r",round(x["resid_P1_r"],2),"p",round(x["resid_P1_p"],4),"ses",round(x["resid_group_ses_r"],2),"sd ratio",round(x["resid_sd_over_raw_sd"],2),{k:[f(q) for q in v] for k,v in x["resid_contrasts"].items()})
for b,x in R["early_late"].items(): print("EL",b,*[(k[7:],round(x[k]["mean"],2),[round(v,2) for v in x[k]["ci975"]]) for k in ("cortex_early","cortex_late","cortex_curvature")],"P1",x["P1_early"],x["P1_late"],x["P1_curvature"],"sat",x["saturation_criterion_met"],"nfdr",x["n_parcels_curvature_fdr"],{r:{k:round(v["mean"],2) for k,v in q.items()} for r,q in x["regions"].items()},x.get("interp_shift_lnE_from_7500"))
print("bpat",json.dumps(R["b_pattern"])[:1500])
for b,x in R["directional"].items(): print("DIR",b,{k:(round(v,3) if isinstance(v,float) else v) for k,v in x.items() if k!="cortex"},round(x["cortex"]["mean"],3),[round(v,3) for v in x["cortex"]["ci975"]])
for k in ("n_sig_parcels_fdr","median_ICC31","median_within_sd","n_floor_limited","map_covariates_r","C11_adjR2"): print(k,R[k])
