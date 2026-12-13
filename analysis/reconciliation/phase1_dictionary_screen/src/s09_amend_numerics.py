"""Amendment A1: numerical sensitivities (MC injection, refined rivals) for the strongest amended
challengers and comparators. Reuses s06 functions unchanged; writes results/amendment/numerics/."""
import copy, sys, time
import numpy as np, pandas as pd
import common as c, s02_panel as P, s06_numerics as S

OUT = c.RESULTS / "amendment" / "numerics"
names = sys.argv[1].split(",")
t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
D = c.load_dictionary(c.LIB_ORIG); rows = P.assign_families(P.rows_and_edges(D))
protos = [c.protocol_by_name(n) for n in names]
se = S.mc_se(D); rng = np.random.default_rng(777); inj = []
for rep in range(5):
    D2 = copy.deepcopy(D); D2.S = D.S + rng.standard_normal(D.S.shape) * se
    inj.append(S.summarize_all(D2, rows, protos, ["th_s1_n16", "th_s1_n64"], f"MC_INJECT_{rep}"))
    print("inject", rep, f"{time.time()-t0:.0f}s", flush=True)
pd.concat(inj).to_csv(OUT / "mc_inject.csv", index=False)
S.refined_broad(D, rows, protos, ["th_s1_n16", "th_s1_n64"]).to_csv(OUT / "refined_rivals.csv", index=False)
print("done", time.time() - t0)
