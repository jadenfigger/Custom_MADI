"""Integrity check and frozen analysis."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from . import design, inference as I, physics, run, util

REQUIRED_KEYS = {"homo": ["T_joint", "T_sep_max", "T_sep", "T_offset", "Y", "noiseless", "draws"],
                 "relax": ["unc_T_joint", "cmp_T_joint", "unc_T_sep_max", "cmp_T_sep_max", "Y", "noiseless", "draws"]}


def thresholds(cfg):
    a = cfg["tests"]["alpha"]
    return {"joint": float(stats.chi2.ppf(1 - a, cfg["tests"]["joint_dof"])),
            "sep": float(stats.chi2.ppf(1 - a / cfg["tests"]["n_channels"], cfg["tests"]["dof_per_channel"])),
            "offset": float(stats.chi2.ppf(1 - a, cfg["tests"]["joint_dof"]))}


def wilson(x, n, z):
    p = x / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


# ----------------------------------------------------------------------------- integrity
def integrity(run_dir: Path, expected, expected_draws=None):
    errors = []
    side_dir = run_dir / "shards"
    present = sorted(p.stem for p in side_dir.glob("*.json")) if side_dir.exists() else []
    exp = set(expected)
    for s in exp - set(present):
        errors.append(f"missing {s}")
    for s in set(present) - exp:
        errors.append(f"unexpected {s}")
    if len(present) != len(set(present)):
        errors.append("duplicate shard ids")
    manifest = []
    for s in sorted(exp & set(present)):
        npz, side = run.shard_paths(run_dir, s)
        meta = json.loads(side.read_text())
        if not npz.exists():
            errors.append(f"no npz {s}")
            continue
        h = util.sha256_file(npz)
        if h != meta["sha256"]:
            errors.append(f"hash mismatch {s}")
            continue
        try:
            with np.load(npz) as z:
                keys = set(z.files)
                variant = meta["variant"]
                for k in REQUIRED_KEYS[variant]:
                    if k not in keys:
                        errors.append(f"{s} missing key {k}")
                if int(z["stage_code"]) != design.STAGES[meta["stage"]]:
                    errors.append(f"{s} stage code mismatch")
                n = meta["n_draws"] if expected_draws is None else expected_draws.get(s, meta["n_draws"])
                if z["Y"].shape != (n, 9, len(z["times"])):
                    errors.append(f"{s} Y shape {z['Y'].shape}")
                if not np.array_equal(z["draws"], np.arange(n)):
                    errors.append(f"{s} draw ids")
                tk = "T_joint" if variant == "homo" else "cmp_T_joint"
                if z[tk].shape != (n,):
                    errors.append(f"{s} {tk} shape")
                if meta["units"].get("times") != "ms":
                    errors.append(f"{s} units")
        except Exception as exc:  # unreadable shard
            errors.append(f"{s} unreadable: {exc!r}")
            continue
        manifest.append({"shard_id": s, "sha256": h, "case_id": meta["case_id"], "stage": meta["stage"], "n_draws": meta["n_draws"]})
    return {"ok": not errors, "errors": errors, "n_expected": len(exp), "n_present": len(present), "manifest": manifest}


def recompute_selected(cfg, run_dir: Path, shard_ids, n=16):
    """Refit the first n stored noisy inputs of selected shards and compare stored statistics."""
    worst = 0.0
    rp = cfg["rate_profile"]
    t = np.asarray(cfg["times_ms"], float)
    for s in shard_ids:
        with np.load(run.shard_paths(run_dir, s)[0]) as z:
            Y = z["Y"][:n]
            o = I.fit_batch(Y, I.homoscedastic_S(float(z["sigma"]), t.size), t, rp["log10_k_min"], rp["log10_k_max"], rp["n_grid"], rp["refine_iters"])
            worst = max(worst, np.abs(o["T_joint"] - z["T_joint"][:n]).max(), np.abs(o["T_sep_max"] - z["T_sep_max"][:n]).max())
            M0 = z["noiseless"]
            Z = util.draw_normals(cfg["root_seed"], int(z["stage_code"]), int(z["case_index"]), range(n), M0.shape)
            worst = max(worst, np.abs(M0[None] + float(z["sigma"]) * Z - Y).max())
    return worst


# ----------------------------------------------------------------------------- loading
def load(run_dir: Path, shard_id):
    with np.load(run.shard_paths(run_dir, shard_id)[0]) as z:
        return {k: z[k] for k in z.files}


def _rates(d, th, prefix=""):
    Tj, Ts, To = d[prefix + "T_joint"], d[prefix + "T_sep_max"], d[prefix + "T_offset"]
    rj = np.nan_to_num(Tj, nan=-np.inf) > th["joint"]
    rs = np.nan_to_num(Ts, nan=-np.inf) > th["sep"]
    return rj, rs, To <= th["offset"]


# ----------------------------------------------------------------------------- analysis
def analyze(cfg, run_dir: Path, out_dir: Path):
    th = thresholds(cfg)
    tasks = design.task_list(cfg)
    by_stage = {}
    for t in tasks:
        by_stage.setdefault(t["stage"], []).append(t)
    res = {"thresholds_conservative": th}

    # --- calibration
    q_j, q_s = {}, {}
    for t in by_stage["calibration"]:
        d = load(run_dir, t["shard_id"])
        q_j[t["case"]["case_id"]] = float(np.quantile(d["T_joint"], 0.95))
        q_s[t["case"]["case_id"]] = float(np.quantile(d["T_sep_max"], 0.95))
    cal = {"joint": max(q_j.values()), "sep": max(q_s.values()), "offset": th["offset"]}
    res["calibration"] = {"per_stratum_q95_joint": q_j, "per_stratum_q95_sep": q_s, "thresholds": cal}

    # --- null sizes (independent test draws)
    z_gate = stats.norm.ppf(1 - cfg["nulls"]["size_family_alpha"] / 14)
    sizes = []
    for t in by_stage["null_test"]:
        d = load(run_dir, t["shard_id"])
        n = d["T_joint"].size
        for lab, thr in (("conservative", th), ("calibrated", cal)):
            rj, rs, _ = _rates(d, thr)
            for test, r in (("joint", rj), ("separate", rs)):
                x = int(r.sum())
                lo, hi = wilson(x, n, z_gate)
                sizes.append({"stratum": t["case"]["case_id"], "threshold": lab, "test": test, "n": n, "rejections": x, "size": x / n, "upper_simult_wilson": hi})
    gate_rows = [s for s in sizes if s["threshold"] == "conservative"]
    size_ok = all(s["upper_simult_wilson"] <= cfg["nulls"]["size_bound_max"] for s in gate_rows)
    res["size_gate"] = {"pass": size_ok, "max_upper": max(s["upper_simult_wilson"] for s in gate_rows), "z": float(z_gate), "bound": cfg["nulls"]["size_bound_max"]}
    _csv(out_dir / "null_sizes.csv", sizes)

    # null diagnostic reference distribution (controls)
    ctrl = {k: [] for k in ("s2_amp", "s2_diff1", "s2_diffstack", "rank_res", "scale_res")}
    for t in by_stage["null_test"]:
        d = load(run_dir, t["shard_id"])
        for k in ctrl:
            ctrl[k].append(d[k])
    ctrl_q95 = {k: float(np.nanquantile(np.concatenate(v), 0.95)) for k, v in ctrl.items()}
    res["control_diagnostic_q95"] = ctrl_q95

    # --- production
    per_case, D_ind = [], []
    for t in by_stage["production"]:
        c = t["case"]
        d = load(run_dir, t["shard_id"])
        rj, rs, unres = _rates(d, th)
        cj, cs, _ = _rates(d, cal)
        n = rj.size
        D_ind.append(rj.astype(int) - rs.astype(int))
        lk = d["logk_joint"]
        wj = np.nan_to_num(d["wide_T_joint"], nan=-np.inf) > th["joint"]
        ws = np.nan_to_num(d["wide_T_sep_max"], nan=-np.inf) > th["sep"]
        nw = wj.size
        row = {
            "case_id": c["case_id"], "L_um": c["L"], "D": c["D"], "break1": c["breaks"][0], "angle_index": c["angle_index"], "n": n,
            "rej_joint": rj.mean(), "rej_sep": rs.mean(), "diff": rj.mean() - rs.mean(), "only_joint": np.mean(rj & ~rs), "only_sep": np.mean(rs & ~rj),
            "rej_joint_cal": cj.mean(), "rej_sep_cal": cs.mean(), "unresolved_transient": unres.mean(),
            "joint_at_bound": np.mean(np.isin(d["joint_reason"], (1, 2))), "joint_failed": np.mean(d["joint_reason"] == 4),
            "sep_any_at_bound": np.mean(d["sep_at_bound"].any(axis=1)),
            "k_joint_median_per_s": float(1000 * np.nanmedian(10 ** lk)),
            "median_T_joint": float(np.median(d["T_joint"])), "median_T_sep_max": float(np.median(d["T_sep_max"])),
            "median_s2_amp": float(np.median(d["s2_amp"])), "frac_s2_amp_gt_ctrl95": float(np.mean(d["s2_amp"] > ctrl_q95["s2_amp"])),
            "median_rank_res": float(np.nanmedian(d["rank_res"])), "median_scale_res": float(np.nanmedian(d["scale_res"])),
            "joint_multi_local": float(np.mean(d["joint_n_local"] > 1)),
            "wide_rej_joint_shift": wj.mean() - rj[:nw].mean(), "wide_rej_sep_shift": ws.mean() - rs[:nw].mean(),
            "wide_median_abs_dlogk": float(np.nanmedian(np.abs(d["wide_logk_joint"] - lk[:nw]))),
            "wide_joint_at_bound": float(np.mean(np.isin(d["wide_joint_reason"], (1, 2)))),
            "noiseless_T_joint_at_sigma": None,
        }
        per_case.append(row)
    D_ind = np.array(D_ind)  # (36, 1000)
    delta = float(D_ind.mean(axis=1).mean())
    # bootstrap
    rng = util.draw_rng(cfg["root_seed"], design.STAGES["bootstrap"], 0, 0)
    nb = cfg["bootstrap"]["n_resamples"]
    nc, nd = D_ind.shape
    boots = np.zeros(nb)
    for ci in range(nc):
        idx = rng.integers(0, nd, size=(nb, nd))
        boots += D_ind[ci][idx].mean(axis=1)
    boots /= nc
    lo, hi = np.quantile(boots, [0.025, 0.975])
    thr = cfg["bootstrap"]["threshold_pp"]
    raw_verdict = "supported" if lo > thr else ("contradicted" if hi < thr else "inconclusive")
    verdict = raw_verdict if size_ok else "inconclusive"
    res["primary"] = {"delta": delta, "ci95": [float(lo), float(hi)], "threshold": thr, "verdict_before_size_gate": raw_verdict, "verdict": verdict,
                      "mean_rej_joint": float(np.mean([r["rej_joint"] for r in per_case])), "mean_rej_sep": float(np.mean([r["rej_sep"] for r in per_case])),
                      "mean_only_joint": float(np.mean([r["only_joint"] for r in per_case])), "mean_only_sep": float(np.mean([r["only_sep"] for r in per_case])),
                      "sd_case_diff": float(np.std([r["diff"] for r in per_case], ddof=1)),
                      "mean_unresolved": float(np.mean([r["unresolved_transient"] for r in per_case])),
                      "calibrated_delta": float(np.mean([r["rej_joint_cal"] - r["rej_sep_cal"] for r in per_case])),
                      "n_cases": nc, "draws_per_case": nd, "bootstrap_resamples": nb}

    # --- noiseless scalar adequacy per case + mode overlap
    t_ms = np.asarray(cfg["times_ms"], float)
    overlap = []
    tasks_m = run.prepare_tasks(cfg)
    matched = {x["case"]["case_id"]: x["case"] for x in tasks_m if x["stage"] == "matched_null"}
    for r in per_case:
        mc = matched[r["case_id"]]
        r["noiseless_T_joint_at_sigma"] = mc["matched_T_noiseless"] / cfg["noise"]["primary_sigma"] ** 2
        r["matched_k_per_s"] = mc["matched_k"] * 1000
        c = next(x for x in design.primary_cases(cfg) if x["case_id"] == r["case_id"])
        sig = physics.signal(design.tube_of(c), cfg["filters"], t_ms)
        cc, lam = sig["c"], sig["lam"]
        terms = np.einsum("in,jn,nt->ntij", cc[:, 1:], cc[:, 1:], np.exp(-np.outer(lam[1:], t_ms)))
        tot = terms.sum(axis=0)
        frac1 = np.linalg.norm(terms[0].reshape(t_ms.size, -1), axis=1) / np.linalg.norm(tot.reshape(t_ms.size, -1), axis=1)
        sv = np.linalg.svd(tot, compute_uv=False)
        r1 = np.sqrt(np.sum(sv[:, 1:] ** 2, axis=1)) / np.linalg.norm(sv, axis=1)
        overlap.append({"case_id": r["case_id"], "mode1_fraction": frac1.tolist(), "transient_rank_residual": r1.tolist(),
                        "lam1_per_s": float(lam[1] * 1000), "lam2_per_s": float(lam[2] * 1000)})
        r["lam1_per_s"] = float(lam[1] * 1000)
        r["mode1_frac_t4"] = float(frac1[0])
        r["transient_rankres_t4"] = float(r1[0])
    res["mode_overlap"] = overlap

    # --- withheld diagnostic
    for t in by_stage["matched_null"]:
        d0 = load(run_dir, t["shard_id"])
        dp = load(run_dir, f"{design.STAGES['production']:02d}_production__{t['case']['case_id']}")
        q95 = float(np.nanquantile(d0["wh_Q"], 0.95))
        r = next(x for x in per_case if x["case_id"] == t["case"]["case_id"])
        r["wh_exceed_null95"] = float(np.mean(np.nan_to_num(dp["wh_Q"], nan=np.inf) > q95))
        r["wh_median_Q"] = float(np.nanmedian(dp["wh_Q"]))
        r["wh_null_median_Q"] = float(np.nanmedian(d0["wh_Q"]))
        zc = np.nanmean(dp["wh_z"], axis=0)
        zn_sd = np.nanstd(d0["wh_z"], axis=0)
        r["wh_max_abs_mean_z_scaled"] = float(np.max(np.abs(zc - np.nanmean(d0["wh_z"], axis=0)) / zn_sd))
        r["wh_anchor_var_rel_mean"] = float(np.nanmean(dp["wh_anchor_var_rel"]))
        r["wh_null_var_rel_mean"] = float(np.nanmean(zn_sd ** 2))
        r["wh_k_fail_frac"] = float(np.mean(np.isnan(dp["wh_logk"])))
    _csv(out_dir / "per_case.csv", per_case)

    # --- secondary noise, mixture, relaxation
    sec = []
    for stg in ("noise_0.002", "noise_0.008", "mixture"):
        for t in by_stage[stg]:
            d = load(run_dir, t["shard_id"])
            rj, rs, un = _rates(d, th)
            sec.append({"analysis": stg, "case_id": t["case"]["case_id"], "n": rj.size, "rej_joint": rj.mean(), "rej_sep": rs.mean(), "diff": rj.mean() - rs.mean(), "unresolved": un.mean()})
    for stg in ("relaxation", "null_relaxation"):
        for t in by_stage[stg]:
            d = load(run_dir, t["shard_id"])
            for v in ("unc_", "cmp_"):
                rj, rs, un = _rates(d, th, prefix=v)
                sec.append({"analysis": f"{stg}_{'uncompensated' if v == 'unc_' else 'compensated'}", "case_id": t["case"]["case_id"], "n": rj.size,
                            "rej_joint": rj.mean(), "rej_sep": rs.mean(), "diff": rj.mean() - rs.mean(), "unresolved": un.mean()})
    _csv(out_dir / "secondary.csv", sec)
    summ = {}
    for a in sorted({s["analysis"] for s in sec}):
        rows = [s for s in sec if s["analysis"] == a]
        summ[a] = {"n_cases": len(rows), "mean_rej_joint": float(np.mean([r["rej_joint"] for r in rows])), "mean_rej_sep": float(np.mean([r["rej_sep"] for r in rows])),
                   "mean_diff": float(np.mean([r["diff"] for r in rows])), "max_rej_joint": float(np.max([r["rej_joint"] for r in rows])),
                   "max_rej_sep": float(np.max([r["rej_sep"] for r in rows]))}
    res["secondary"] = summ

    # --- sensitivity
    z2 = stats.norm.ppf(0.975)
    sens = []
    for t in by_stage["sensitivity"]:
        d = load(run_dir, t["shard_id"])
        rj, rs, _ = _rates(d, th)
        n = rj.size
        for test, r in (("joint", rj), ("separate", rs)):
            lo_, hi_ = wilson(int(r.sum()), n, z2)
            sens.append({"alpha": t["case"]["alpha"], "test": test, "n": n, "power": r.mean(), "wilson_lo": lo_, "wilson_hi": hi_})
    _csv(out_dir / "sensitivity.csv", sens)
    first = {}
    for test in ("joint", "separate"):
        ok = [s["alpha"] for s in sens if s["test"] == test and s["wilson_lo"] >= cfg["sensitivity"]["power_target"]]
        first[test] = min(ok) if ok else None
    res["sensitivity"] = {"first_alpha_lower95_ge_0.8": first}

    # --- censoring summary
    res["censoring"] = {"mean_joint_at_bound": float(np.mean([r["joint_at_bound"] for r in per_case])), "mean_sep_any_at_bound": float(np.mean([r["sep_any_at_bound"] for r in per_case])),
                        "mean_joint_failed": float(np.mean([r["joint_failed"] for r in per_case])),
                        "wide_range_mean_shift_joint": float(np.mean([r["wide_rej_joint_shift"] for r in per_case])),
                        "wide_range_mean_shift_sep": float(np.mean([r["wide_rej_sep_shift"] for r in per_case])),
                        "wide_range_mean_at_bound": float(np.mean([r["wide_joint_at_bound"] for r in per_case]))}
    best = min(per_case, key=lambda r: r["noiseless_T_joint_at_sigma"])
    worst = min(per_case, key=lambda r: r["diff"])
    res["examples"] = {"best_scalar_fit_case": best["case_id"], "best_scalar_noiseless_T": best["noiseless_T_joint_at_sigma"],
                       "least_favorable_case": worst["case_id"], "least_favorable_diff": worst["diff"]}
    res["bootstrap_quantiles"] = {str(q): float(np.quantile(boots, q)) for q in (0.005, 0.025, 0.5, 0.975, 0.995)}
    util.atomic_write_json(out_dir / "outcomes.json", res)
    return res, per_case, sens, sec


def _csv(path: Path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    util.atomic_write_text(path, buf.getvalue())
