"""Stage 2 endpoints, locality, lattice, comparators, hardware table (lead-owned; DESIGN §2.6-§5).

    python stage2/endpoints.py            # after stage2/run_fits.py; writes stage2/out/endpoints.json + tables/*.csv

Reads the verified production merge and the per-fit npz files written by run_fits.py. Local CPU, minutes.
Preregistered rules are applied as written (DESIGN v1 + pre-data amendments A0-A15). Post hoc amendments A16
(bank-grid quantization) and A17 (G9 failure handling) are applied only in sections labelled EXPLORATORY.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import least_squares
from scipy.special import erf, erfc

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(HERE))
import fitlib  # noqa: E402
import pas  # noqa: E402  (imported by fitlib)
from ccv import schema as S, units as U  # noqa: E402
from run_fits import nine, rows_from_batches, MERGED, OUT as FITS  # noqa: E402

OUT = HERE / "out"
TAB = OUT / "tables"
MARGIN = math.log(1.25)          # 0.223
SE_BUDGET = 0.045
T15 = float(stats.t.ppf(0.95, 15))   # 90% two-sided (TOST at 5% each), 15 df (16 batches)
GRID_STEP = 0.077                # ln V spacing of the bank nodes (measured; A16)
GRID_SD = GRID_STEP / math.sqrt(12.0)
SIG9 = fitlib.shell_sigma()
SIGMA_M = U.SIGMA_M
NEUROPIL_BANK = REPO / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz"
SCANNER_GMAX = {"Connectome 1.0 (CDMD), 300 mT/m": 300.0, "Connectome 2.0, 500 mT/m": 500.0,
                "clinical reference, 80 mT/m": 80.0}

CONNECTED = ["rad_thick_l10", "rad_thick_l20", "rad_thick_l40", "rad_thick_l80", "rad_thick_l160",
             "rad_thin", "small_soma", "branched"]
ELL = {"rad_thick_l10": 10, "rad_thick_l20": 20, "rad_thick_l40": 40, "rad_thick_l80": 80, "rad_thick_l160": 160}
SPHERES = ["sph_R4", "sph_R5", "sph_R6", "sph_R8", "sph_match"]
MATCHED = ["sph_match", "rad_thick_l40", "rad_thin", "small_soma", "branched"]
TWINS = {"rad_thick_l40": "cap_thick_l40", "rad_thin": "cap_thin"}


# ------------------------------------------------------------------------------------------------ helpers
def jk_se(x):
    x = np.asarray(x, float)
    n = x.size
    return float(np.sqrt((n - 1) / n * ((x - x.mean()) ** 2).sum()))


def jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_csv(name, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(TAB / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def equiv_call(est, se, margin=MARGIN):
    lo, hi = est - T15 * se, est + T15 * se
    if se > SE_BUDGET:
        return "inconclusive (numerical)", lo, hi
    if -margin < lo and hi < margin:
        return "inside", lo, hi
    if hi < -margin or lo > margin:
        return "outside", lo, hi
    return "inconclusive", lo, hi


class Fits:
    def __init__(self, d=FITS):
        self.d = Path(d)
        self.cache = {}

    def get(self, rid, bank, proto, cond="primary"):
        k = (rid, bank, proto, cond)
        if k not in self.cache:
            p = self.d / f"{rid}__{bank}__{proto}__{cond}.npz"
            if not p.exists():
                self.cache[k] = None
            else:
                with np.load(p, allow_pickle=False) as z:
                    self.cache[k] = {f: z[f] for f in z.files}
        return self.cache[k]

    def summary(self, rid, bank, proto, cond="primary"):
        f = self.get(rid, bank, proto, cond)
        if f is None:
            return None
        s = dict(lnV_med=float(f["lnV_med"][0]), lnV_mean=float(f["lnV_mean"][0]), lnV_sd=float(f["lnV_sd"][0]),
                 lnV_q025=float(f["lnV_q025"][0]), lnV_q975=float(f["lnV_q975"][0]),
                 lnV_q16=float(f["lnV_q16"][0]), lnV_q84=float(f["lnV_q84"][0]),
                 se_mc_med=jk_se(f["lnV_med"][1:17]), se_mc_mean=jk_se(f["lnV_mean"][1:17]),
                 chi2_min=float(f["chi2_min"][0]), acceptable=bool(f["acceptable"][0]),
                 rms_resid_sigma=float(np.sqrt(f["chi2_min"][0] / 9.0)),
                 edge_mass=float(f["edge_mass"][0]), k_med=float(f["k_med"][0]), k_mean=float(f["k_mean"][0]),
                 k_q025=float(f["k_q025"][0]), k_q975=float(f["k_q975"][0]), k_mass0=float(f["k_mass0"][0]),
                 k_mass_max=float(f["k_mass_max"][0]), dchi2_k0=float(f["dchi2_k0"][0]),
                 se_mc_kmean=jk_se(f["k_mean"][1:17]), V_min=float(f["V_min"][0]), k_min=float(f["k_min"][0]),
                 vi_min=float(f["vi_min"][0]), amp_min=float(f["amp_min"][0]), n_eff=float(f["n_eff"][0]))
        if f["lnV_med"].size > 17:
            nm, nmean = f["lnV_med"][17:], f["lnV_mean"][17:]
            s.update(noise_lnV_med_q=np.percentile(nm, [2.5, 50, 97.5]).tolist(),
                     noise_lnV_mean_q=np.percentile(nmean, [2.5, 50, 97.5]).tolist(),
                     noise_lnV_sd=float(nm.std(ddof=1)),
                     noise_frac_acceptable=float(np.mean(f["acceptable"][17:])),
                     noise_k_q025_pos_frac=float(np.mean(f["k_q025"][17:] > 0)),
                     noise_spurious_frac=float(np.mean((f["dchi2_k0"][17:] > 3.84) & (f["k_q025"][17:] > 0))))
        return s


def load_merged():
    z = np.load(MERGED, allow_pickle=False)
    man = json.loads(str(z["manifest_json"][()]))
    runs = {r["run_id"]: r for r in man["runs"]}
    meta = {rid: json.loads(str(z[f"{rid}__meta_json"][()])) for rid in runs}
    return z, runs, meta


def truth(meta_r, D):
    g = meta_r["info"]["geometry"]
    cv = g.get("cell_volumes_um3") or [g["V_um3"]]
    r_p = g.get("process_radius_um") or 0.0
    morph = g.get("morph", {})
    n_p = morph.get("n_p", g.get("n_primary", 0)) or 0
    ell = morph.get("ell_p", g.get("ell_p"))
    t = dict(V_cell_pL=g["V_um3"] / 1000, V_soma_pL=g["V_soma_um3"] / 1000, V_proc_pL=g["V_process_um3"] / 1000,
             f_p=g["V_process_um3"] / g["V_um3"], n_compartments=len(cv), V_cmp_pL=float(np.mean(cv)) / 1000,
             A_over_V=g["A_over_V"], V_over_A=1 / g["A_over_V"], r_p=r_p, n_primary=n_p, ell_p=ell,
             process_length_um=g.get("process_length_um"), topology=g.get("topology"), V_SE_um3=g.get("V_SE", 0.0),
             estimator=g.get("estimator"))
    LD = math.sqrt(6 * D * 57.0)
    d0 = g.get("d0") or 0.0
    if g.get("topology", "").startswith("radial") and ell is not None:
        t["V_within_LD_pL"] = (g["V_soma_um3"] + n_p * math.pi * r_p ** 2 * max(0.0, min(ell, LD - (g.get("R_s", 0) or 0)))) / 1000
    else:
        t["V_within_LD_pL"] = float("nan")
    t["L_D_um"] = LD
    return t


# ------------------------------------------------------------------------------------------------ G9 extras
def g9_analysis(z, runs, meta, F):
    out = {"signal": {}, "lnV": {}, "transfer": {}}
    for cell in ("rad_thick_l40", "rad_thin"):
        rids = {1.0: f"vox_{cell}_D3", 0.5: f"conv_{cell}_ts0p5_D3", 0.25: f"conv_{cell}_ts0p25_D3"}
        Sm = {ts: z[f"{rid}__S_powder"].mean(0) for ts, rid in rids.items()}
        Sse = {ts: z[f"{rid}__S_powder"].std(0, ddof=1) / 4 for ts, rid in rids.items()}
        sig = {}
        for proto in ("CDMD", "C2"):
            sh = fitlib.protocol_shells(proto)
            f = {ts: np.array([Sm[ts][p, bc] for *_, p, bc in sh]) for ts in rids}
            se = {ts: np.array([Sse[ts][p, bc] for *_, p, bc in sh]) for ts in rids}
            d1, d2 = f[1.0] - f[0.5], f[0.5] - f[0.25]
            ext = {}
            for p in (0.5, 1.0):
                f0 = f[0.25] - d2 / (2 ** p - 1)
                ext[f"p{p}"] = dict(S1_minus_S0_max=float(np.abs(f[1.0] - f0).max()),
                                    S1_minus_S0=(f[1.0] - f0).tolist())
            sig[proto] = dict(S1_minus_S025=(f[1.0] - f[0.25]).tolist(),
                              max_abs_S1_minus_S025=float(np.abs(f[1.0] - f[0.25]).max()),
                              se_diff=np.sqrt(se[1.0] ** 2 + se[0.25] ** 2).tolist(),
                              ratio_d1_d2=(d1 / np.where(np.abs(d2) > 0, d2, np.nan)).tolist(),
                              richardson=ext, threshold=SIGMA_M / 5)
        out["signal"][cell] = sig
        lv = {}
        for bank, proto in (("CDMD", "CDMD"), ("C2", "C2"), ("UNIV", "CDMD"), ("UNIV", "C2"),
                            ("UNIV", "X_d8_D13-30"), ("UNIV", "X_d6_D19-49")):
            vals = {}
            for ts, rid in rids.items():
                s = F.summary(rid, bank, proto)
                vals[ts] = s
            if any(v is None for v in vals.values()):
                continue
            row = {}
            for est in ("lnV_mean", "lnV_med"):
                f1, f5, f25 = (vals[t][est] for t in (1.0, 0.5, 0.25))
                se = {t: vals[t]["se_mc_mean" if est == "lnV_mean" else "se_mc_med"] for t in vals}
                d2 = f5 - f25
                row[est] = dict(ts1=f1, ts05=f5, ts025=f25, se=[se[1.0], se[0.5], se[0.25]],
                                bias_ts1_vs_ts025=f1 - f25,
                                bias_p05=f1 - (f25 - d2 / (2 ** 0.5 - 1)), bias_p1=f1 - (f25 - d2))
            row["chi2_ts"] = [vals[t]["chi2_min"] for t in (1.0, 0.5, 0.25)]
            lv[f"{bank}:{proto}"] = row
        out["lnV"][cell] = lv
        tr = {}
        for ts, rid in rids.items():
            c = z[f"{rid}__counters"].sum(0)
            nw = int(z[f"{rid}__n_walkers"].sum())
            i = S.CELL_COUNTERS.index("soma_to_process")
            tr[str(ts)] = dict(soma_to_process_per_walker_per_ms=float(c[i] / nw / U.T_MAX_MS),
                               tunnel_blocks_per_walker=float(c[S.CELL_COUNTERS.index("tunnel_blocks")] / nw),
                               wall_rejects_frac=float(c[S.CELL_COUNTERS.index("wall_rejects")] / c[0]))
        r1, r25 = tr["1.0"]["soma_to_process_per_walker_per_ms"], tr["0.25"]["soma_to_process_per_walker_per_ms"]
        tr["rel_change_1_vs_025"] = r1 / r25 - 1
        tr["within_5pct"] = abs(r1 / r25 - 1) <= 0.05
        out["transfer"][cell] = tr
    # conservative ln V bias used in exploratory SE_num: max |bias| over cells, p in {0.5, 1} and ts1-vs-ts025
    bias = {}
    for proto_key in ("CDMD:CDMD", "C2:C2"):
        b = []
        for cell in out["lnV"]:
            r = out["lnV"][cell].get(proto_key)
            if r:
                b += [abs(r["lnV_mean"][k]) for k in ("bias_ts1_vs_ts025", "bias_p05", "bias_p1")]
        bias[proto_key] = max(b) if b else float("nan")
    out["bias_lnV_conservative"] = bias
    return out


# ------------------------------------------------------------------------------------------------ endpoints
def endpoint_tables(F, meta, D, bank_proto, bias_g9, label):
    """Per-cell summaries and E1-E8 at one (D, bank/protocol) condition."""
    bank, proto = bank_proto
    rows, per = [], {}
    morphs = SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values())
    for mid in morphs:
        rid = f"vox_{mid}_D{int(D)}"
        s = F.summary(rid, bank, proto)
        if s is None:
            continue
        t = truth(meta[rid], D)
        junction = mid not in SPHERES and mid != "caps_iso"
        bias = bias_g9 if junction else 0.0
        se_pre = math.sqrt(s["se_mc_med"] ** 2 + bias ** 2)                      # preregistered SE_num
        se_med = math.sqrt(s["se_mc_med"] ** 2 + bias ** 2 + GRID_SD ** 2)       # A16 + A17
        se_mean = math.sqrt(s["se_mc_mean"] ** 2 + bias ** 2)                   # A16 continuous summary + A17
        truthV = t["V_cmp_pL"] if mid.startswith("cap_") else t["V_cell_pL"]
        r = dict(morph=mid, run_id=rid, D=D, bank=bank, protocol=proto, **{k: t[k] for k in (
            "V_cell_pL", "V_soma_pL", "V_proc_pL", "f_p", "n_compartments", "V_cmp_pL", "A_over_V", "r_p",
            "V_within_LD_pL")},
            V_app_med_pL=math.exp(s["lnV_med"]), V_app_mean_pL=math.exp(s["lnV_mean"]),
            r_cell_med=s["lnV_med"] - math.log(truthV), r_cell_mean=s["lnV_mean"] - math.log(truthV),
            r_soma_med=s["lnV_med"] - math.log(t["V_soma_pL"]) if t["V_soma_pL"] > 0 else float("nan"),
            r_soma_mean=s["lnV_mean"] - math.log(t["V_soma_pL"]) if t["V_soma_pL"] > 0 else float("nan"),
            r_whole_med=s["lnV_med"] - math.log(t["V_cell_pL"]),
            lnV_q025=s["lnV_q025"], lnV_q975=s["lnV_q975"], lnV_sd=s["lnV_sd"],
            se_mc_med=s["se_mc_med"], se_mc_mean=s["se_mc_mean"], g9_bias=bias, grid_sd=GRID_SD,
            se_num_prereg=se_pre, se_num_med=se_med, se_num_mean=se_mean,
            chi2_min=s["chi2_min"], acceptable=s["acceptable"], rms_resid_sigma=s["rms_resid_sigma"],
            edge_mass=s["edge_mass"], edge_limited=s["edge_mass"] > 0.2,
            k_med=s["k_med"], k_mean=s["k_mean"], k_q025=s["k_q025"], k_q975=s["k_q975"],
            k_mass0=s["k_mass0"], dchi2_k0=s["dchi2_k0"],
            noise_lnV_q=s.get("noise_lnV_med_q"), noise_lnV_sd=s.get("noise_lnV_sd"),
            noise_frac_acceptable=s.get("noise_frac_acceptable"), noise_spurious_frac=s.get("noise_spurious_frac"))
        rows.append(r)
        per[mid] = (r, s)
    out = {"cells": rows}

    def call(est, se):
        c, lo, hi = equiv_call(est, se)
        return dict(est=est, se=se, ci90=[lo, hi], call=c)

    # E6 compact recovery
    e6 = {}
    for mid in SPHERES + ["caps_iso"]:
        if mid in per:
            r = per[mid][0]
            e6[mid] = dict(median=call(r["r_cell_med"], r["se_num_med"]), mean=call(r["r_cell_mean"], r["se_num_mean"]),
                           prereg=call(r["r_cell_med"], r["se_num_prereg"]))
            e6[mid]["accurate_prereg"] = e6[mid]["prereg"]["call"] == "inside"
    sph_ok = all(e6[m]["prereg"]["call"] == "inside" for m in SPHERES if m in e6)
    out["E6"] = dict(per_cell=e6, all_spheres_accurate=sph_ok,
                     consequence=None if sph_ok else "E1-E5 conditional on fitter bias; re-expressed relative to sph_match")
    # E1 accuracy (+ relative to sph_match)
    e1 = {}
    sm = per.get("sph_match", (None,))[0]
    for mid in CONNECTED + list(TWINS.values()):
        if mid not in per:
            continue
        r = per[mid][0]
        d = dict(median=call(r["r_cell_med"], r["se_num_med"]), mean=call(r["r_cell_mean"], r["se_num_mean"]),
                 prereg=call(r["r_cell_med"], r["se_num_prereg"]))
        if sm is not None:
            rel = r["r_whole_med"] - sm["r_cell_med"]
            relm = (r["lnV_q025"] * 0 + math.log(r["V_app_mean_pL"]) - math.log(r["V_cell_pL"])) - sm["r_cell_mean"]
            d["rel_sph_match_median"] = call(rel, math.hypot(r["se_num_med"], sm["se_num_med"]))
            d["rel_sph_match_mean"] = call(relm, math.hypot(r["se_num_mean"], sm["se_num_mean"]))
        e1[mid] = d
    out["E1"] = dict(per_cell=e1, A0_noise_free_shrinkage=0.079)
    # E2 slope over the thick l-series
    xs, ys_med, ys_mean, jk_med, jk_mean, used = [], [], [], [], [], []
    for mid, ell in ELL.items():
        if mid not in per:
            continue
        r, s = per[mid]
        f = F.get(r["run_id"], bank, proto)
        if r["edge_limited"]:
            continue
        used.append(mid)
        xs.append(math.log(r["V_cell_pL"]))
        ys_med.append(f["lnV_med"][0]); ys_mean.append(f["lnV_mean"][0])
        jk_med.append(f["lnV_med"][1:17]); jk_mean.append(f["lnV_mean"][1:17])
    e2 = {"cells_used": used}
    if len(xs) >= 3:
        x = np.array(xs)
        sxx = ((x - x.mean()) ** 2).sum()

        def slope(y):
            return float(np.polyfit(x, y, 1)[0])

        for est, ys, jk in (("median", ys_med, jk_med), ("mean", ys_mean, jk_mean)):
            b = slope(np.array(ys))
            bj = np.array([slope(np.array([jk[c][i] for c in range(len(x))])) for i in range(16)])
            se_mc = jk_se(bj)
            se_bias = 2 * bias_g9 / (x.max() - x.min())          # A17: worst-case differential G9 bias
            se_grid = GRID_SD / math.sqrt(sxx) if est == "median" else 0.0
            se = math.sqrt(se_mc ** 2 + se_bias ** 2 + se_grid ** 2)
            lo, hi = b - T15 * se, b + T15 * se
            if 0.8 <= lo and hi <= 1.2:
                c = "tracks whole cell"
            elif -0.2 <= lo and hi <= 0.2:
                c = "insensitive to process volume"
            elif 0.2 < lo and hi < 0.8:
                c = "partial"
            elif hi < -0.2:
                # not anticipated by DESIGN §5 (which maps it to 'inconclusive'); labelled explicitly (A19)
                c = "inconclusive by rule: NEGATIVE slope, CI entirely below -0.2 (outside all preregistered categories)"
            else:
                c = "inconclusive"
            e2[est] = dict(beta=b, se_mc=se_mc, se_bias=se_bias, se_grid=se_grid, se=se, ci90=[lo, hi], call=c,
                           se_mc_prereg=jk_se(bj) if est == "median" else None)
            sel = [i for i, m in enumerate(used) if ELL[m] <= 40]
            if len(sel) >= 2:
                e2[est]["secondary_l_le_40_descriptive"] = float(np.polyfit(x[sel], np.array(ys)[sel], 1)[0])
        # slope against soma-volume hypothesis: ln V_app on ln V_soma is undefined (V_soma fixed); report the
        # fraction of the l-series V_cell range covered by V_app
        e2["lnVapp_range_over_lnVcell_range"] = float((max(ys_mean) - min(ys_mean)) / (x.max() - x.min()))
    out["E2"] = e2
    # E3 connectivity
    e3 = {}
    for conn, cap in TWINS.items():
        if conn in per and cap in per:
            rc, rp = per[conn][0], per[cap][0]
            fc, fp = F.get(rc["run_id"], bank, proto), F.get(rp["run_id"], bank, proto)
            dmed = rc["r_whole_med"] - (math.log(rp["V_app_med_pL"]) - math.log(rp["V_cell_pL"]))
            dmean = math.log(rc["V_app_mean_pL"]) - math.log(rp["V_app_mean_pL"])
            se_med = math.sqrt(rc["se_mc_med"] ** 2 + rp["se_mc_med"] ** 2 + bias_g9 ** 2 + 2 * GRID_SD ** 2)
            se_mean = math.sqrt(rc["se_mc_mean"] ** 2 + rp["se_mc_mean"] ** 2 + bias_g9 ** 2)
            se_pre = math.sqrt(rc["se_mc_med"] ** 2 + rp["se_mc_med"] ** 2 + bias_g9 ** 2)
            d = {}
            for k, (est, se) in dict(median=(dmed, se_med), mean=(dmean, se_mean), prereg=(dmed, se_pre)).items():
                c, lo, hi = equiv_call(est, se)
                d[k] = dict(est=est, se=se, ci90=[lo, hi],
                            call={"inside": "connectivity-blind", "outside": "connectivity-sensitive"}.get(c, c))
            if fc is not None and fc["lnV_med"].size > 17 and fp["lnV_med"].size > 17:
                dn = fc["lnV_med"][17:] - fp["lnV_med"][17:]
                d["noise_q"] = np.percentile(dn, [2.5, 50, 97.5]).tolist()
            d["truth_ln_Vcell_over_Vcmp"] = math.log(rc["V_cell_pL"] / rp["V_cmp_pL"])
            e3[conn] = d
    out["E3"] = e3
    # E4 shape at matched volume
    vals = {m: per[m][0] for m in MATCHED if m in per}
    if len(vals) == len(MATCHED):
        e4 = {}
        for est, key, sek in (("median", "V_app_med_pL", "se_num_med"), ("mean", "V_app_mean_pL", "se_num_mean"),
                              ("prereg", "V_app_med_pL", "se_num_prereg")):
            lv = {m: math.log(v[key]) for m, v in vals.items()}
            rng = max(lv.values()) - min(lv.values())
            se = max(v[sek] for v in vals.values())
            c = ("volume-determined" if rng + 2 * se <= MARGIN else
                 "shape-dependent" if rng - 2 * se > MARGIN else "inconclusive")
            if se > SE_BUDGET:
                c = "inconclusive (numerical)"
            e4[est] = dict(lnV=lv, range=rng, se_num=se, call=c,
                           argmax=max(lv, key=lv.get), argmin=min(lv, key=lv.get))
        out["E4"] = e4
    # E5 soma vs cell
    e5 = {}
    for mid in ("small_soma", "rad_thick_l40"):
        if mid in per:
            r = per[mid][0]
            d = {}
            for est, rs, rc, se in (("median", r["r_soma_med"], r["r_cell_med"], r["se_num_med"]),
                                    ("mean", r["r_soma_mean"], r["r_cell_mean"], r["se_num_mean"]),
                                    ("prereg", r["r_soma_med"], r["r_cell_med"], r["se_num_prereg"])):
                cs, cc = equiv_call(rs, se)[0], equiv_call(rc, se)[0]
                d[est] = dict(ln_Vapp_over_Vsoma=rs, r_cell=rc, se=se, soma_call=cs, cell_call=cc,
                              reports_soma=(cs == "inside" and abs(rc) > MARGIN))
            e5[mid] = d
    out["E5"] = e5
    # E7 apparent exchange at zero permeability
    e7 = {}
    for mid in CONNECTED + list(TWINS.values()) + SPHERES + ["caps_iso"]:
        if mid in per:
            r, s = per[mid]
            spurious = (r["dchi2_k0"] > 3.84) and (r["k_q025"] > 0)
            e7[mid] = dict(k_med=r["k_med"], k_mean=r["k_mean"], k_q025=r["k_q025"], k_q975=r["k_q975"],
                           k_mass0=r["k_mass0"], dchi2_k0=r["dchi2_k0"], se_mc_kmean=s["se_mc_kmean"],
                           call="spurious exchange" if spurious else (
                               "supported at zero" if r["dchi2_k0"] <= 3.84 else "dchi2>3.84 but CrI includes 0"),
                           noise_spurious_frac=r["noise_spurious_frac"])
    out["E7"] = e7
    return out


def e8_timing(F, meta, D, bias_g9):
    """Q4: ln(V_CDMD/V_C2) with the paired jackknife (same batches feed both protocols)."""
    out = {}
    for mid in SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values()):
        rid = f"vox_{mid}_D{int(D)}"
        a, b = F.get(rid, "CDMD", "CDMD"), F.get(rid, "C2", "C2")
        if a is None or b is None:
            continue
        junction = mid not in SPHERES and mid != "caps_iso"
        bias = bias_g9 if junction else 0.0
        d = {}
        for est in ("lnV_med", "lnV_mean"):
            diff = a[est][0] - b[est][0]
            se_mc = jk_se(a[est][1:17] - b[est][1:17])
            se = math.sqrt(se_mc ** 2 + bias ** 2 + (2 * GRID_SD ** 2 if est == "lnV_med" else 0.0))
            se_pre = math.sqrt(se_mc ** 2 + bias ** 2)
            c, lo, hi = equiv_call(diff, se)
            cp = equiv_call(diff, se_pre)[0]
            nz = a[est][17:] - b[est][17:] if a[est].size > 17 and b[est].size > 17 else None
            d[est] = dict(est=float(diff), se_mc=se_mc, se=se, ci90=[lo, hi],
                          call={"inside": "agree", "outside": "disagree"}.get(c, c),
                          call_prereg={"inside": "agree", "outside": "disagree"}.get(cp, cp),
                          noise_q=np.percentile(nz, [2.5, 50, 97.5]).tolist() if nz is not None else None)
        # crossed decomposition on the universal bank (same bank for all four timings)
        u = {p: F.get(rid, "UNIV", p) for p in U.PROTOCOLS}
        if all(v is not None for v in u.values()):
            L = {p: (float(v["lnV_mean"][0]), v["lnV_mean"][1:17]) for p, v in u.items()}
            Lm = {p: float(v["lnV_med"][0]) for p, v in u.items()}

            def contrast(p, q):
                return dict(mean=L[p][0] - L[q][0], se_mc=jk_se(L[p][1] - L[q][1]), median=Lm[p] - Lm[q])

            d["univ"] = dict(
                lnV_mean={p: L[p][0] for p in L}, lnV_med=Lm,
                chi2={p: float(u[p]["chi2_min"][0]) for p in u},
                total_CDMD_minus_C2=contrast("CDMD", "C2"),
                Delta_effect_at_delta8=contrast("CDMD", "X_d8_D13-30"),
                delta_effect_at_Delta13_30=contrast("X_d8_D13-30", "C2"),
                delta_effect_at_Delta19_49=contrast("CDMD", "X_d6_D19-49"),
                Delta_effect_at_delta6=contrast("X_d6_D19-49", "C2"))
            rb = F.get(rid, "CDMD", "CDMD")
            d["refined_minus_univ_CDMD_lnV_mean"] = float(rb["lnV_mean"][0] - u["CDMD"]["lnV_mean"][0])
            d["refined_minus_univ_C2_lnV_mean"] = float(b["lnV_mean"][0] - u["C2"]["lnV_mean"][0])
        out[mid] = d
    return out


# ------------------------------------------------------------------------------------------------ shared fit, prediction
def stick_powder(b_ms_um2, Dpar):
    x = np.sqrt(np.maximum(b_ms_um2 * Dpar, 1e-12))
    return np.sqrt(np.pi) / 2 * erf(x) / x


def fit_stick_ball(m, b):
    bb = b / 1000.0

    def model(p):
        f, Dp, Db = p
        return f * stick_powder(bb, Dp) + (1 - f) * np.exp(-bb * Db)

    best = None
    for f0 in (0.5, 0.8):
        for Dp0 in (1.0, 2.5):
            for Db0 in (0.5, 2.0):
                r = least_squares(lambda p: (model(p) - m) / SIG9, [f0, Dp0, Db0],
                                  bounds=([0, 0.01, 0.01], [1, 4.0, 4.0]))
                if best is None or r.cost < best.cost:
                    best = r
    return best.x, model, float(2 * best.cost)


class Neuropil:
    def __init__(self):
        z = np.load(NEUROPIL_BANK)
        self.theta = z["theta"].astype(float)
        self.S = {"CDMD": z["S_cdmd"].astype(float), "C2": z["S_c2"].astype(float)}

    def fit_predict(self, m, src, dst):
        L = (((self.S[src] - m[None, :]) / SIG9) ** 2).sum(1)
        i = int(L.argmin())
        w = np.exp(-0.5 * (L - L.min()))
        w /= w.sum()
        return dict(chi2_min=float(L[i]), theta_min=self.theta[i].tolist(),
                    theta_post_mean=(w @ self.theta).tolist(), pred_min=self.S[dst][i], pred_post=w @ self.S[dst])


def prediction_errors(z, F, banks, D=3.0):
    """Fit protocol X, predict protocol Y (both directions) for every D = 3 voxel cell; also shared-fit loss."""
    try:
        npl = Neuropil()
    except Exception as e:  # pragma: no cover
        npl = None
        print("neuropil comparator unavailable:", e)
    sh = {p: fitlib.protocol_shells(p) for p in ("CDMD", "C2")}
    bvec = np.array([b for _, _, b, _, _ in sh["CDMD"]])
    assert np.allclose(bvec, [b for _, _, b, _, _ in sh["C2"]])
    Lsig = {p: banks[p].signals(sh[p], 1.0) for p in ("CDMD", "C2")}
    q = banks["CDMD"].q

    def key(bk):
        return list(zip(np.round(np.log(bk.rho), 4), np.round(np.log(bk.V), 4), np.round(bk.kio, 4)))

    kc = {k: i for i, k in enumerate(key(banks["CDMD"]))}
    match_c2_to_cdmd = np.array([kc.get(k, -1) for k in key(banks["C2"])])
    ok_match = match_c2_to_cdmd >= 0
    idx_cdmd_for_c2 = match_c2_to_cdmd[ok_match]
    idx_c2 = np.flatnonzero(ok_match)
    # map: for each CDMD member, the C2 member with the same node (or -1)
    map_cd_to_c2 = -np.ones(banks["CDMD"].N, int)
    map_cd_to_c2[idx_cdmd_for_c2] = idx_c2
    map_c2_to_cd = -np.ones(banks["C2"].N, int)
    map_c2_to_cd[idx_c2] = idx_cdmd_for_c2
    maps = {("CDMD", "C2"): map_cd_to_c2, ("C2", "CDMD"): map_c2_to_cd}
    rows = []
    for mid in SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values()):
        rid = f"vox_{mid}_D{int(D)}"
        a = F.get(rid, "CDMD", "CDMD")
        b = F.get(rid, "C2", "C2")
        if a is None or b is None:
            continue
        m = {"CDMD": a["signal"][0], "C2": b["signal"][0]}
        sh_loss = fitlib.shared_fit_loss(m["CDMD"], banks["CDMD"], sh["CDMD"], m["C2"], banks["C2"], sh["C2"])
        for src, dst in (("CDMD", "C2"), ("C2", "CDMD")):
            obs = m[dst]
            res = {}
            ll = pas.loglik(m[src][None], Lsig[src], SIG9)[0]
            mp = maps[(src, dst)]
            okm = mp >= 0
            w = q[: len(ll)] * 0 + banks[src].q
            w = w * np.exp(ll - ll.max())
            w = w * okm
            w /= w.sum()
            pred = w[okm] @ Lsig[dst][mp[okm]]
            res["MADI_posterior"] = pred
            chi_all = (((m[src][None] - Lsig[src]) / SIG9) ** 2).sum(1)
            imin = int(np.where(okm, chi_all, np.inf).argmin())
            res["MADI_minloss"] = Lsig[dst][mp[imin]]
            p, model, chi = fit_stick_ball(m[src], bvec)
            res["stick_ball"] = model(p)
            res["copy_matched_b"] = m[src]
            npinfo = None
            if npl is not None:
                npinfo = npl.fit_predict(m[src], src, dst)
                res["neuropil_post"] = npinfo["pred_post"]
                res["neuropil_minloss"] = npinfo["pred_min"]
            row = dict(morph=mid, fit_on=src, predict=dst, L_shared=sh_loss["L_shared"], L_sep=sh_loss["L_sep"],
                       dL_shared=sh_loss["dL"], n_matched=sh_loss["n_matched"],
                       stick_fit_chi2=chi, stick_params=list(map(float, p)))
            for k, v in res.items():
                e = (np.asarray(v) - obs) / SIG9
                row[f"rms_{k}"] = float(np.sqrt((e ** 2).mean()))
                row[f"chi2_{k}"] = float((e ** 2).sum())
                row[f"maxpos_{k}"] = float(e.max())     # predicted above observed (signal over-predicted)
                row[f"maxneg_{k}"] = float(e.min())     # predicted below observed
                row[f"mean_{k}"] = float(e.mean())
            if npinfo:
                row["neuropil_fit_chi2"] = npinfo["chi2_min"]
                row["neuropil_theta_min"] = npinfo["theta_min"]
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ signal-only tests
def signal_only(z, D=3.0):
    """Connected vs capped twin and CDMD-vs-C2 copy differences at the nine shells, in sigma_m units."""
    out = {}
    for conn, cap in TWINS.items():
        a = f"vox_{conn}_D{int(D)}"
        b = f"vox_{cap}_D{int(D)}"
        d = {}
        for proto in ("CDMD", "C2"):
            Sa = fitlib.voxel_signal(nine(z[f"{a}__S_powder"], proto), [x[2] for x in fitlib.protocol_shells(proto)], 0.8, D)
            Sb = fitlib.voxel_signal(nine(z[f"{b}__S_powder"], proto), [x[2] for x in fitlib.protocol_shells(proto)], 0.8, D)
            diff = Sa.mean(0) - Sb.mean(0)
            se = np.sqrt(Sa.var(0, ddof=1) / 16 + Sb.var(0, ddof=1) / 16)
            d[proto] = dict(diff_over_sigma_shell=(diff / SIG9).tolist(), z=(diff / se).tolist(),
                            max_abs_over_sigma=float(np.abs(diff / SIG9).max()),
                            chi2_vs_sigma=float(((diff / SIG9) ** 2).sum()))
        out[f"{conn}_vs_{cap}"] = d
    return out


# ------------------------------------------------------------------------------------------------ locality
def locality(z, runs, meta):
    rows = []
    nine_masks = {p: fitlib.protocol_shells(p) for p in U.PROTOCOLS}
    for rid, run in runs.items():
        if run["kind"] != "locality_pair":
            continue
        info = meta[rid]["info"]
        loc = info["geometry_A"]["locality"]
        rp = info["geometry_A"]["process_radius_um"]
        D = float(run["D"])
        nw = z[f"{rid}__n_walkers"].astype(float)
        n = nw.sum()
        enc = z[f"{rid}__enc_count"].sum(0)
        dS = z[f"{rid}__dS_powder"]
        dS_m, dS_se = dS.mean(0), dS.std(0, ddof=1) / 4
        tau = z[f"{rid}__tau_hist"].sum(0)
        for p in range(U.N_PAIRS):
            k = int(enc[p])
            ucb = 1 - 0.05 ** (1 / n) if k == 0 else float(stats.beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0
            d_, D_ = U.TIMING_PAIRS[p]
            T = d_ + D_
            # 1-D first-passage reference at the effective distance d_enc + 2 r_p (A8): mean over the 2-um window
            u = np.linspace(0, 2, 201)
            x0 = loc["d_enc"] + 2 * rp + u
            p1d = float(np.mean(erfc(x0 / np.sqrt(4 * D * T))))
            proto = [pr for pr, (a, b) in U.PROTOCOLS.items() if p in (a, b)][0]
            cols = [bc for *_, pp, bc in nine_masks[proto] if pp == p]
            v = np.abs(dS_m[p, cols])
            rows.append(dict(run_id=rid, variant=loc["variant"], d_enc=loc["d_enc"], d_eff=loc["d_enc"] + 2 * rp, D=D,
                             pair=U.PAIR_LABELS[p], T_ms=T, P_enc=k / n, P_enc_ucb95=ucb, P_1d_ref=p1d,
                             max_abs_dS=float(v.max()), se_at_max=float(dS_se[p, cols][v.argmax()]),
                             bound_2ucb=2 * ucb, bound_ratio=float(v.max() / (2 * ucb)),
                             bound_violation=bool(np.any(np.abs(dS_m[p]) - 2 * ucb > 3 * dS_se[p])),
                             below_sigma_over_5=bool(v.max() < SIGMA_M / 5),
                             below_sigma_over_5_upper=bool((v + 2 * dS_se[p, cols]).max() < SIGMA_M / 5),
                             dV_B_minus_A_um3=loc["B_minus_A_volume_um3"],
                             tau_never_frac=float(tau[-1] / tau.sum()), tau_median_ms=_tau_median(tau)))
    # distance at which |dS| < sigma_m/5, per variant / D / pair
    dist = {}
    for v in ("extent", "connectivity"):
        for D in (2.0, 3.0):
            for p in U.PAIR_LABELS:
                rr = sorted([r for r in rows if r["variant"] == v and r["D"] == D and r["pair"] == p],
                            key=lambda r: r["d_enc"])
                below = [r["d_enc"] for r in rr if r["below_sigma_over_5_upper"]]
                # smallest d_enc beyond which every larger d_enc is also below
                thr = None
                for r in rr:
                    if all(x["below_sigma_over_5_upper"] for x in rr if x["d_enc"] >= r["d_enc"]):
                        thr = r["d_enc"]
                        break
                dist[f"{v}|D{D:g}|{p}"] = thr
    return rows, dist


def _tau_median(h):
    h = np.asarray(h, float)
    c = np.cumsum(h[:-1])
    tot = h.sum()
    if c[-1] < tot / 2:
        return float("inf")
    return float(np.searchsorted(c, tot / 2))


# ------------------------------------------------------------------------------------------------ lattice
def lattice(z, runs, meta, F):
    ti = {k: i for i, k in enumerate(S.LATTICE_TALLIES)}
    rows = []
    for rid, run in sorted(runs.items()):
        if run["kind"] != "lattice":
            continue
        info = meta[rid]["info"]
        T = z[f"{rid}__lattice_tallies"].astype(float)
        ts = info["ts_ms"]
        kb = T[:, ti["cross_out_accepted"]] / (T[:, ti["steps_inside"]] * ts) * 1000.0
        kin = T[:, ti["cross_in_accepted"]] / (T[:, ti["steps_outside"]] * ts) * 1000.0
        fe = z[f"{rid}__first_exit_hist"].sum(0).astype(float)
        nin = T[:, ti["n_start_inside"]].sum()
        surv = 1 - np.cumsum(fe[:-1]) / nin
        r = dict(run_id=rid, k_true=info["k_true_s"], k_eq5_label=info["k_eq5_label_s"], p_cross=info["p_cross"],
                 vi=info["vi_lattice"], k_phys=float(kb.mean()), k_phys_se=float(kb.std(ddof=1) / 4),
                 k_in_phys=float(kin.mean()),
                 frac_time_inside=float(T[:, ti["steps_inside"]].sum() / (T[:, ti["steps_inside"]] + T[:, ti["steps_outside"]]).sum()),
                 out_minus_in_crossings=float(T[:, ti["cross_out_accepted"]].sum() - T[:, ti["cross_in_accepted"]].sum()),
                 crossings_out=float(T[:, ti["cross_out_accepted"]].sum()), crossings_in=float(T[:, ti["cross_in_accepted"]].sum()),
                 double_cross_accepted=float(T[:, ti["double_cross_accepted"]].sum()),
                 survival_at_10_30_57ms=[float(surv[9]), float(surv[29]), float(surv[-1])])
        r["ratio_keq5_over_kphys"] = r["k_eq5_label"] / r["k_phys"] if r["k_phys"] > 0 else float("nan")
        for bank in ("CDMD", "C2"):
            for cond in ("primary", "amp", "flat"):
                s = F.summary(rid, bank, bank, cond)
                if s is None:
                    continue
                r[f"{bank}_{cond}_k_med"] = s["k_med"]
                r[f"{bank}_{cond}_k_mean"] = s["k_mean"]
                r[f"{bank}_{cond}_k_se_mc"] = s["se_mc_kmean"]
                r[f"{bank}_{cond}_k_ci95"] = [s["k_q025"], s["k_q975"]]
                r[f"{bank}_{cond}_dchi2_k0"] = s["dchi2_k0"]
                r[f"{bank}_{cond}_V_app_pL"] = math.exp(s["lnV_med"])
                r[f"{bank}_{cond}_chi2"] = s["chi2_min"]
                r[f"{bank}_{cond}_vi_min"] = s["vi_min"]
        rows.append(r)
    e9 = {}
    for bank in ("CDMD", "C2"):
        k0 = [r for r in rows if r["k_true"] == 0]
        k60 = [r for r in rows if r["k_true"] == 60]
        if k0 and k60 and f"{bank}_primary_k_mean" in k0[0] and f"{bank}_primary_k_mean" in k60[0]:
            d = k60[0][f"{bank}_primary_k_mean"] - k0[0][f"{bank}_primary_k_mean"]
            se = math.hypot(k60[0][f"{bank}_primary_k_se_mc"], k0[0][f"{bank}_primary_k_se_mc"])
            e9[bank] = dict(k_fit60_minus_k_fit0=d, se=se,
                            call="exchange sensitivity demonstrated" if d > 2 * se else "not demonstrated")
    return rows, e9


# ------------------------------------------------------------------------------------------------ hardware
def hardware():
    rows = []
    for proto in U.PROTOCOLS:
        for d, D, b, p, bc in fitlib.protocol_shells(proto):
            G = float(U.gradient_mT_per_m(b, d, D))
            row = dict(protocol=proto, delta_ms=d, Delta_ms=D, b=b, G_mT_per_m=G)
            for name, g in SCANNER_GMAX.items():
                row[f"feasible_{name.split(',')[0]}"] = G <= g
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ mixtures (exploratory)
def mixtures(z, meta, banks):
    mixes = {"sphR5+thick_l40": ["sph_R5", "rad_thick_l40"],
             "l-series(10..160)": list(ELL), "sph_match+small_soma": ["sph_match", "small_soma"]}
    out = {}
    for name, comps in mixes.items():
        for proto in ("CDMD", "C2"):
            Sb, Vs = 0, []
            for mid in comps:
                rid = f"vox_{mid}_D3"
                V = meta[rid]["info"]["geometry"]["V_um3"]
                Sb = Sb + V * z[f"{rid}__S_powder"]
                Vs.append(V)
            Sb = Sb / sum(Vs)
            sh = fitlib.protocol_shells(proto)
            Sv = fitlib.voxel_signal(Sb, U.B_COLUMNS[None, None, :], 0.8, 3.0)
            m = rows_from_batches(nine(Sv, proto))
            res = fitlib.fit(m, banks[proto], sh)
            lm = np.array([r["lnV_mean"] for r in res])
            Vcm = np.mean(Vs) / 1000
            out[f"{name}|{proto}"] = dict(V_countmean_pL=Vcm, V_volweighted_pL=sum(v * v for v in Vs) / sum(Vs) / 1000,
                                          V_app_med_pL=res[0]["V_app"], V_app_mean_pL=float(np.exp(lm[0])),
                                          r_countmean=float(lm[0] - math.log(Vcm)), se_mc=jk_se(lm[1:]),
                                          chi2=res[0]["chi2_min"])
    return out


# ------------------------------------------------------------------------------------------------ mechanism (EXPLORATORY, A19)
def mechanism(z, meta, banks, F):
    """Post hoc: is V_app of a connected cell the V_app of its disconnected compartments, mixed by volume?

    (1) soma-relative contrast: ln V_app(cell) - ln V_app(isolated sphere of the same soma radius);
    (2) compartment-mixture predictor: S_mix = (1 - f_p) S_sphere(R_s) + f_p S_caps_iso (intracellular signals,
        volume-weighted = equilibrium spin weighting of disconnected compartments), then the same voxel model and fit.
        caps_iso is r = 1, l = 40; cells with other process radii are flagged as approximate.
    """
    out = {}
    soma_of = {m: "sph_R6" for m in CONNECTED if m != "small_soma"}
    soma_of["small_soma"] = "sph_R4"
    soma_of.update({c: "sph_R6" for c in TWINS.values()})
    for proto in ("CDMD", "C2"):
        sh = fitlib.protocol_shells(proto)
        for mid, sph in soma_of.items():
            rid = f"vox_{mid}_D3"
            fc = F.get(rid, proto, proto)
            fs = F.get(f"vox_{sph}_D3", proto, proto)
            g = meta[rid]["info"]["geometry"]
            fp = g["V_process_um3"] / g["V_um3"]
            d = dict(f_p=fp, soma_ref=sph, approx=(g.get("process_radius_um") != 1.0 or mid == "branched"))
            d["soma_rel"] = float(fc["lnV_mean"][0] - fs["lnV_mean"][0])
            d["soma_rel_se"] = math.hypot(jk_se(fc["lnV_mean"][1:17]), jk_se(fs["lnV_mean"][1:17]))
            Sm = (1 - fp) * z[f"vox_{sph}_D3__S_powder"] + fp * z["vox_caps_iso_D3__S_powder"]
            Sv = fitlib.voxel_signal(Sm, U.B_COLUMNS[None, None, :], 0.8, 3.0)
            m = rows_from_batches(nine(Sv, proto))
            res = fitlib.fit(m, banks[proto], sh)
            lm = np.array([r["lnV_mean"] for r in res])
            km = np.array([r["k_mean"] for r in res])
            d.update(mix_lnV=float(lm[0]), mix_V_pL=float(math.exp(lm[0])), mix_chi2=res[0]["chi2_min"],
                     mix_k_med=res[0]["k_med"], mix_dchi2_k0=res[0]["dchi2_k0"],
                     cell_lnV=float(fc["lnV_mean"][0]), cell_k_med=float(fc["k_med"][0]),
                     cell_minus_mix=float(fc["lnV_mean"][0] - lm[0]),
                     cell_minus_mix_se=math.hypot(jk_se(fc["lnV_mean"][1:17]), jk_se(lm[1:])),
                     k_cell_minus_mix=float(fc["k_mean"][0] - km[0]))
            # signal-level distance between the cell and its compartment mixture
            Sc = fitlib.voxel_signal(z[f"{rid}__S_powder"], U.B_COLUMNS[None, None, :], 0.8, 3.0)
            dc = nine(Sc, proto).mean(0) - nine(Sv, proto).mean(0)
            d["signal_cell_minus_mix_max_sigma"] = float(np.abs(dc / SIG9).max())
            d["signal_cell_minus_mix_chi2"] = float(((dc / SIG9) ** 2).sum())
            out[f"{mid}|{proto}"] = d
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z, runs, meta = load_merged()
    F = Fits()
    banks = {"CDMD": fitlib.load_bank("CDMD"), "C2": fitlib.load_bank("C2")}
    res = {"note": "Preregistered calls use the posterior median and SE_num = sqrt(SE_MC^2 + G9 bias^2) ('prereg'). "
                   "A16 adds the bank-grid term to the median ('median') and reports the posterior mean ('mean'). "
                   "G9 failed, so under DESIGN §3 every junction-dependent endpoint is INVALID as preregistered; "
                   "all calls on connected cells/twins are EXPLORATORY (A17).",
           "T15_90": T15, "margin": MARGIN, "grid_sd": GRID_SD}
    g9 = g9_analysis(z, runs, meta, F)
    res["G9"] = g9
    bias = g9["bias_lnV_conservative"]
    res["primary_D3_CDMD"] = endpoint_tables(F, meta, 3.0, ("CDMD", "CDMD"), bias["CDMD:CDMD"], "primary")
    res["coprimary_D3_C2"] = endpoint_tables(F, meta, 3.0, ("C2", "C2"), bias["C2:C2"], "C2")
    res["E8_D3"] = e8_timing(F, meta, 3.0, max(bias.values()))
    res["secondary_D2_CDMD"] = endpoint_tables(F, meta, 2.0, ("CDMD", "CDMD"), bias["CDMD:CDMD"], "D2")
    res["secondary_D2_C2"] = endpoint_tables(F, meta, 2.0, ("C2", "C2"), bias["C2:C2"], "D2")
    res["E8_D2"] = e8_timing(F, meta, 2.0, max(bias.values()))
    # sensitivities: r_cell (posterior mean and median) per condition, D = 3 and D = 2
    sens = []
    for D in (3.0, 2.0):
        for mid in SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values()):
            rid = f"vox_{mid}_D{int(D)}"
            t = truth(meta[rid], D)
            tv = t["V_cmp_pL"] if mid.startswith("cap_") else t["V_cell_pL"]
            for proto in ("CDMD", "C2"):
                for cond in ("primary", "amp", "flat", "vi65", "vi90", "De1", "De2", "De3", "density", "arith", "alpha1"):
                    s = F.summary(rid, proto, proto, cond)
                    if s is None:
                        continue
                    sens.append(dict(morph=mid, D=D, protocol=proto, condition=cond,
                                     r_med=s["lnV_med"] - math.log(tv), r_mean=s["lnV_mean"] - math.log(tv),
                                     r_soma_mean=s["lnV_mean"] - math.log(t["V_soma_pL"]) if t["V_soma_pL"] > 0 else float("nan"),
                                     se_mc_mean=s["se_mc_mean"], chi2=s["chi2_min"], acceptable=s["acceptable"],
                                     edge_mass=s["edge_mass"], k_med=s["k_med"], k_q025=s["k_q025"],
                                     dchi2_k0=s["dchi2_k0"], amp_min=s["amp_min"], vi_min=s["vi_min"],
                                     noise_lnV_sd=s.get("noise_lnV_sd")))
    write_csv("sensitivity.csv", sens)
    res["sensitivity_rows"] = len(sens)
    # ts = 0.25 us endpoints for the two convergence cells (EXPLORATORY: best-converged signals)
    conv = {}
    for cell in ("rad_thick_l40", "rad_thin"):
        for ts in ("ts0p5", "ts0p25"):
            rid = f"conv_{cell}_{ts}_D3"
            t = truth(meta[f"vox_{cell}_D3"], 3.0)
            for proto in ("CDMD", "C2"):
                s = F.summary(rid, proto, proto)
                if s:
                    conv[f"{cell}|{ts}|{proto}"] = dict(r_cell_med=s["lnV_med"] - math.log(t["V_cell_pL"]),
                                                       r_cell_mean=s["lnV_mean"] - math.log(t["V_cell_pL"]),
                                                       r_soma_mean=s["lnV_mean"] - math.log(t["V_soma_pL"]),
                                                       se_mc_mean=s["se_mc_mean"], chi2=s["chi2_min"],
                                                       k_med=s["k_med"], dchi2_k0=s["dchi2_k0"])
    res["convergence_cells_endpoints"] = conv
    # junction transfer rates (never k_io)
    jt = []
    for rid, run in runs.items():
        if run["kind"] in ("voxel", "convergence"):
            c = z[f"{rid}__counters"].sum(0)
            nw = int(z[f"{rid}__n_walkers"].sum())
            g = meta[rid]["info"]["geometry"]
            fs = g["V_soma_um3"] / g["V_um3"]
            i = S.CELL_COUNTERS.index("soma_to_process")
            jt.append(dict(run_id=rid, ts_us=run["ts_us"], D=run["D"], f_soma=fs,
                           soma_to_process_per_walker_ms=c[i] / nw / U.T_MAX_MS,
                           rate_per_soma_walker_s=(c[i] / nw / U.T_MAX_MS / fs * 1000) if fs > 0 else float("nan"),
                           process_to_soma_per_walker_ms=c[S.CELL_COUNTERS.index("process_to_soma")] / nw / U.T_MAX_MS,
                           tunnel_blocks=int(c[S.CELL_COUNTERS.index("tunnel_blocks")]),
                           wall_reject_frac=c[S.CELL_COUNTERS.index("wall_rejects")] / c[0]))
    write_csv("junction_transfer.csv", jt)
    res["signal_only_D3"] = signal_only(z, 3.0)
    pe = prediction_errors(z, F, banks)
    write_csv("prediction_errors.csv", pe)
    res["prediction_errors"] = pe
    loc_rows, loc_dist = locality(z, runs, meta)
    write_csv("locality.csv", loc_rows)
    res["locality"] = dict(distance_below_sigma_over_5=loc_dist, n_rows=len(loc_rows),
                           any_bound_violation=any(r["bound_violation"] for r in loc_rows),
                           max_bound_ratio=max(r["bound_ratio"] for r in loc_rows))
    lat_rows, e9 = lattice(z, runs, meta, F)
    write_csv("lattice.csv", lat_rows)
    res["lattice"] = lat_rows
    res["E9"] = e9
    hw = hardware()
    write_csv("hardware.csv", hw)
    res["hardware"] = hw
    res["mixtures_exploratory"] = mixtures(z, meta, banks)
    res["mechanism_exploratory"] = mechanism(z, meta, banks, F)
    for key in ("primary_D3_CDMD", "coprimary_D3_C2", "secondary_D2_CDMD", "secondary_D2_C2"):
        write_csv(f"cells_{key}.csv", res[key]["cells"])
    (OUT / "endpoints.json").write_text(json.dumps(res, indent=1, default=jsonable))
    print("wrote", OUT / "endpoints.json")


if __name__ == "__main__":
    main()
