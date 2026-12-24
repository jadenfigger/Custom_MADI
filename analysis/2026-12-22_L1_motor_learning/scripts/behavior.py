"""Independent parser for the MSL logs. Writes work/behavior_blocks.csv, work/behavior_subject.csv and
checks the authors' published table (offline gains, cumulative MOG/MONG)."""
import glob, os, re, sys, numpy as np, pandas as pd, scipy.io as sio
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "../../data/external/griffa_zenodo_20527091/behavior/behavior"))
SEQ = [4, 1, 3, 2, 4]
rows, seqs, meta = [], [], []
for f in sorted(glob.glob(ROOT + "/behavior_raw_data/sub-*/beh/ses-0*/*.mat")):
    sub, ses = re.search(r"(sub-\d+)_(ses-\d+)\.mat", f).groups()
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    log = [[str(x) for x in np.atleast_1d(r)] for r in m["logoriginal"]]
    p = m["param"]
    meta.append(dict(subject=sub, beh_session=ses, task=p.task, start=pd.Timestamp(*[int(t) for t in p.time]),
                     seq=" ".join(map(str, p.seqA)), n_blocks_param=p.nbBlocksDayOne if "One" in p.task else p.nbBlocksDayTwo))
    block, keys, times = None, [], []
    def close():
        if block is None: return
        # authors' rule: every '3' keypress is a sequence attempt; correct when flanked 4-1-3-2-4,
        # not re-using keys of the immediately preceding attempt
        idx = [i for i, k in enumerate(keys) if k == 3]; good = []
        for n, i in enumerate(idx):
            if 2 <= i <= len(keys) - 3 and keys[i-2:i+3] == SEQ and (n == 0 or idx[n-1] + 2 != i - 2):
                good.append((n + 1, i))
        iti = [(times[i+2] - times[i-2]) / 4 for _, i in good]
        for (n, i), v in zip(good, iti): seqs.append(dict(subject=sub, beh_session=ses, block=block, n_seq=n, iti=v))
        rows.append(dict(subject=sub, beh_session=ses, block=block, n_keys=len(keys), n_attempt=len(idx), n_correct=len(good),
                         iti=np.mean(iti) if iti else np.nan, duration=times[-1] - times[0] if keys else np.nan))
    for r in log:
        lab = r[2] if len(r) > 2 else ""
        if "Block" in lab: close(); block, keys, times = int(re.search(r"\d+", lab).group()), [], []
        elif r[1] == "Rest" and block is not None: close(); block = None
        elif block is not None and lab.isdigit(): keys.append(int(lab)); times.append(float(r[0]))
    close()
B, S, M = pd.DataFrame(rows), pd.DataFrame(seqs), pd.DataFrame(meta)
out = []
for sub, g in S.groupby("subject"):
    d = dict(subject=sub)
    for ses, lo, hi, tag in (("ses-01", 13, 15, "end"), ("ses-02", 1, 3, "ret"), ("ses-01", 1, 3, "start"), ("ses-02", 6, 8, "ret_late")):
        q = g[(g.beh_session == ses) & g.block.between(lo, hi)]; b = B[(B.subject == sub) & (B.beh_session == ses) & B.block.between(lo, hi)]
        d["iti_" + tag] = q.iti.mean(); d["acc_" + tag] = b.n_correct.sum() / (12 * 3); d["cps_" + tag] = b.n_correct.sum() / b.duration.sum()
        d["nblk_" + tag] = len(b)
    q = g[g.beh_session == "ses-01"].groupby("block").iti.agg(["first", "last"])
    d["mog"] = (q["last"].values[:-1] - q["first"].values[1:]).sum(); d["mong"] = (q["first"] - q["last"]).values[:-1].sum()
    d["offline_gain_pct"] = 100 * (d["iti_end"] - d["iti_ret"]) / d["iti_end"]
    out.append(d)
O = pd.DataFrame(out)
W = HERE + "/work/"; B.to_csv(W + "behavior_blocks.csv", index=False); S.to_csv(W + "behavior_sequences.csv", index=False)
O.to_csv(W + "behavior_subject.csv", index=False); M.to_csv(W + "behavior_meta.csv", index=False)
if __name__ == "__main__":
    P = pd.read_csv(ROOT + "/cum_micro_gains_and_offline_gains.csv").merge(O, on="subject", how="outer", indicator=True)
    print("in only one table:", P[P._merge != "both"][["subject", "_merge"]].values.tolist())
    for a, b in (("cum_mog", "mog"), ("cum_mong", "mong"), ("offline_gains", "offline_gain_pct")): print(a, "max abs diff", (P[a] - P[b]).abs().max(), "n", (P[a] - P[b]).notna().sum())
    t = M.pivot(index="subject", columns="beh_session", values="start"); h = (t["ses-02"] - t["ses-01"]).dt.total_seconds() / 3600
    print("hours between behavioral sessions:", h.describe().round(2).to_dict()); print(h.round(1).to_dict())
    print(M.groupby(["beh_session", "task", "seq", "n_blocks_param"]).size())
    print(B.groupby(["beh_session", "block"])[["iti", "n_correct", "n_keys"]].agg(["mean", "min", "count"]).round(3).to_string())
