"""Numerical validation gates on a merged file (DESIGN §3). Works for preflight, pilot and production merges.

    python stage2/validate_merged.py <merged.npz> <qc.json> <out.json>

Gates computed here: G1 (b = 0), G3 (sphere M2), G6 (equilibrium occupancy), G7 (rotation, if present),
G8 (continuity, capped twins have no soma<->process transfer), G9 (ts convergence, if present),
G10 (locality identity, the |dS| <= 2 P_enc bound, nearby power), angular convergence, lattice tallies
(k_phys vs k_true vs the Eq. 5 label), throughput. Every gate reports `phase`; preflight and pilot values are
smoke or pilot results and are never production evidence.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from ccv import schema as S, theory, units as U  # noqa: E402

B0 = U.b_col(0.0)


def nine_shell_mask():
    """(8, 32) bool: the nine acquired shells of each protocol (incl. crossed)."""
    m = np.zeros((U.N_PAIRS, U.N_B), bool)
    for ps, pl in U.PROTOCOLS.values():
        for p, b in U.nine_shell_columns(ps, pl):
            m[p, b] = True
    return m


NINE = nine_shell_mask()


def se(a, axis=0):
    a = np.asarray(a, float)
    n = a.shape[axis]
    return a.std(axis=axis, ddof=1) / math.sqrt(n) if n > 1 else np.full(a.shape[1:], np.nan)


def clopper_upper(k, n, alpha=0.05):
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k))


def load(merged):
    z = np.load(merged, allow_pickle=False)
    man = json.loads(str(z["manifest_json"][()]))
    runs = {r["run_id"]: r for r in man["runs"]}
    data = {}
    for k in z.files:
        if "__" in k:
            rid, name = k.split("__", 1)
            data.setdefault(rid, {})[name] = z[k]
    meta = {rid: json.loads(str(d.pop("meta_json")[()])) for rid, d in data.items() if "meta_json" in d}
    return man, runs, data, meta


def main(merged, qc_path, out_path):
    man, runs, data, meta = load(merged)
    qc = json.loads(Path(qc_path).read_text())
    phase = man["phase"]
    res = {"phase": phase, "manifest_version": man["manifest_version"], "merged_sha256": qc.get("merged_sha256"),
           "complete": qc.get("complete"), "gates": {}, "runs": {}}
    G = res["gates"]
    fails = []

    def gate(name, ok, **kw):
        G.setdefault(name, []).append(dict(ok=bool(ok), **kw))
        if not ok:
            fails.append(name)

    for rid, d in data.items():
        run = runs[rid]
        kind = run["kind"]
        info = meta[rid]["info"]
        rr = res["runs"][rid] = {"kind": kind, "n_batches": int(run["n_batches"]),
                                 "walkers": int(d["n_walkers"].sum())}
        q = qc["runs"].get(rid, {})
        if q.get("elapsed_s"):
            rr["walker_steps_per_s"] = q["walker_steps"] / q["elapsed_s"]
            rr["elapsed_s"] = q["elapsed_s"]
            rr["gpu_name"] = q.get("gpu_name")
        sfx = ["_A", "_B"] if kind == "locality_pair" else [""]
        for s in sfx:
            Sp = d["S_powder" + s]
            # G1
            gate("G1_b0", np.all(Sp[:, :, B0] == 1.0), run=rid + s, max_dev=float(np.abs(Sp[:, :, B0] - 1).max()))
            # angular convergence at the nine shells: 64-dir and 32-dir (even subset) arithmetic means vs exact
            Sm = Sp.mean(0)
            a64 = d["S_dir_cos" + s].astype(float).mean(0).mean(-1)
            a32 = d["S_dir_cos" + s].astype(float).mean(0)[:, :, ::2].mean(-1)
            dev64 = float(np.abs(a64 - Sm)[NINE].max())
            dev32 = float(np.abs(a32 - Sm)[NINE].max())
            rr["angular_dev64" + s], rr["angular_dev32" + s] = dev64, dev32
            rr["S_powder_mean" + s] = Sm[NINE].round(6).tolist()
            rr["S_powder_se_max" + s] = float(np.nanmax(se(Sp)[NINE])) if Sp.shape[0] > 1 else None
            if kind == "lattice":
                continue
            c = d["counters" + s].sum(0)
            cd = dict(zip(S.CELL_COUNTERS, map(int, c)))
            rr["counters" + s] = cd
            gate("G8_continuity", cd["cell_violations"] == 0 and cd["outside_violations"] == 0, run=rid + s)
            # G6 equilibrium: soma fraction at t = 0 and every snapshot vs V_soma / V_cell
            geo = info.get("geometry") or info.get("geometry" + s)
            if geo and geo.get("V_soma_um3") is not None and kind != "locality_pair":  # locality starts in a window
                frac0 = geo["V_soma_um3"] / geo["V_um3"]
                twin = "capped" in str(geo.get("topology", "")) or "twin" in json.dumps(geo.get("morph", ""))
                n = int(d["n_walkers"].sum())
                occ = d["soma_occ" + s].sum(0) / n
                zsc = (occ - frac0) / math.sqrt(max(frac0 * (1 - frac0), 1e-12) / n)
                gate("G6_equilibrium", np.all(np.abs(zsc) < 4) or frac0 in (0.0, 1.0), run=rid + s,
                     expected=frac0, observed_min=float(occ.min()), observed_max=float(occ.max()),
                     max_abs_z=float(np.abs(zsc).max()), note="estimated V" if geo.get("V_SE", 0) > 0 else "exact V")
                if twin:
                    gate("G8_twin_no_transfer", cd["soma_to_process"] == 0 and cd["process_to_soma"] == 0, run=rid + s)
            # G3 sphere
            morph = run["morphology"]
            if morph.get("builder") == "sphere":
                R = float(morph["kwargs"]["R"])
                M2 = d["M2" + s]  # (nb, 8, 3, 3)
                per = np.trace(M2, axis1=2, axis2=3) / 3.0  # (nb, 8)
                ref = np.array([theory.sphere_M2(R, run["D"], *U.TIMING_PAIRS[p]) for p in range(U.N_PAIRS)])
                rel = per.mean(0) / ref - 1
                rse = se(per) / ref
                tol = 0.015 + 5 * np.nan_to_num(rse, nan=0.0)
                gated = R >= 6.0
                ok = bool(np.all(np.abs(rel) <= tol)) if gated else True
                gate("G3_sphere_M2", ok, run=rid + s, R=R, gated=gated, rel_err=rel.round(4).tolist(),
                     rel_se=np.round(rse, 4).tolist())
        if kind == "locality_pair":
            nwalk = d["n_walkers"]
            enc = d["enc_count"].sum(0)
            N = int(nwalk.sum())
            P = enc / N
            ucb = np.array([clopper_upper(int(k), N) for k in enc])
            dS = d["dS_powder"]
            per_batch = dS  # each batch value is a mean over that batch's walkers
            m = per_batch.mean(0)
            s_ = se(per_batch)
            viol = (np.abs(m) - 2 * ucb[:, None]) > 3 * np.nan_to_num(s_, nan=0.0)
            gate("G10_identity", int(d["identity_violations"].sum()) == 0, run=rid)
            gate("G10_bound", not viol.any(), run=rid, n_violations=int(viol.sum()))
            lab = run.get("labels", {}) or run["morphology"]["kwargs"]
            d_enc = float(run["morphology"]["kwargs"]["d_enc"])
            z_near = np.abs(m) / np.where(s_ > 0, s_, np.inf)
            power = bool((z_near[NINE] > 5).any())
            rr.update(d_enc=d_enc, P_enc=P.tolist(), P_enc_ucb95=ucb.tolist(),
                      max_abs_dS_nine=float(np.abs(m)[NINE].max()), max_z_dS_nine=float(z_near[NINE].max()),
                      tau_never_fraction=float(d["tau_hist"][:, -1].sum() / N),
                      dS_below_sigma_over_5=bool(np.abs(m)[NINE].max() < U.SIGMA_M / 5))
            if d_enc <= 1.0:
                gate("G10_nearby_power", power, run=rid, max_z=float(z_near[NINE].max()))
        if kind == "lattice":
            T = d["lattice_tallies"].sum(0)
            td = dict(zip(S.LATTICE_TALLIES, map(int, T)))
            ts = info["ts_ms"]
            k_phys = td["cross_out_accepted"] / (td["steps_inside"] * ts) * 1e3 if td["steps_inside"] else float("nan")
            k_in = td["cross_in_accepted"] / (td["steps_outside"] * ts) * 1e3 if td["steps_outside"] else float("nan")
            vi_occ = td["steps_inside"] / (td["steps_inside"] + td["steps_outside"])
            nout = max(td["cross_out_accepted"], 1)
            rr.update(tallies=td, k_true_s=info["k_true_s"], k_phys_s=k_phys, k_in_per_outside_s=k_in,
                      k_eq5_label_s=info["k_eq5_label_s"], p_cross=info["p_cross"],
                      ratio_phys_over_eq5=(k_phys / info["k_eq5_label_s"]) if info["k_eq5_label_s"] else None,
                      vi_occupancy=vi_occ, vi_geometric=info["vi_lattice"],
                      k_phys_rel_se=1 / math.sqrt(nout))
            if info["k_true_s"] == 0:
                gate("lattice_zero_crossings", td["cross_out_accepted"] + td["cross_in_accepted"] == 0, run=rid)
            else:
                gate("lattice_k_calibration", abs(k_phys / info["k_true_s"] - 1) < 4 / math.sqrt(nout) + 0.02,
                     run=rid, k_phys=k_phys, k_true=info["k_true_s"])
    # G7 rotation and G9 convergence (pairs present in the same merge)
    for rid, run in runs.items():
        if rid not in data:
            continue
        mo = run["morphology"]
        if mo.get("builder") == "rotated":
            base = [r for r, x in runs.items() if x["morphology"] == mo["of"] and x["D"] == run["D"]
                    and x["ts_us"] == run["ts_us"] and r in data and r != rid]
            for b in base:
                a1, a2 = data[rid]["S_powder"], data[b]["S_powder"]
                diff = a1.mean(0) - a2.mean(0)
                cse = np.sqrt(se(a1) ** 2 + se(a2) ** 2)
                z = np.abs(diff)[NINE] / np.where(cse[NINE] > 0, cse[NINE], np.inf)
                gate("G7_rotation", bool((z < 5).all()), run=f"{rid} vs {b}", max_z=float(z.max()),
                     max_abs_diff=float(np.abs(diff)[NINE].max()))
        if run["kind"] == "convergence":
            ref = run.get("labels", {}).get("ts_ref_run")
            if ref in data:
                dd = data[rid]["S_powder"].mean(0) - data[ref]["S_powder"].mean(0)
                gate("G9_ts_convergence", float(np.abs(dd)[NINE].max()) < U.SIGMA_M / 5, run=f"{rid} vs {ref}",
                     max_abs_diff=float(np.abs(dd)[NINE].max()), threshold=U.SIGMA_M / 5)
            else:
                G.setdefault("G9_ts_convergence", []).append(dict(ok=None, run=rid, note="ts = 1 us reference not in this merge"))
    res["failed_gates"] = sorted(set(fails))
    res["all_pass"] = not fails
    Path(out_path).write_text(json.dumps(res, indent=1, default=float))
    print(f"phase={phase} runs={len(data)} all_pass={res['all_pass']} failed={res['failed_gates']}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
