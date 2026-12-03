"""CLI for the fixed-delta A-optimal exact-N design mode.

    python -m analysis.adaptive_protocol.run_aopt --build-cache            # once (reads the WSL share)
    python -m analysis.adaptive_protocol.run_aopt --pilot                  # short feasibility/timing pilot
    python -m analysis.adaptive_protocol.run_aopt --variants V1 V2 --budgets 4 8 16   # full search

Outputs: <output>/<variant>/N<k>/{best_protocol.csv, summary.json, restarts.csv}; <output>/theta.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from . import aopt, aopt_data
from .aopt_data import DEFAULT_CONFIG
from .core import PARAMS, REPO, clean, dumps


def theta_report(problem):
    p, ex = problem.all_node_params, problem.excluded
    kio = np.unique(p[:, 2])
    return {
        "complete_stencil_nodes": int(problem.n_all_nodes), "theta_nodes_after_all_exclusions": int(problem.n_theta),
        "excluded_nodes": int(len(ex)),
        "criterion": "non-PD (core.diagnostics criteria, pd_rtol) with ALL V1 candidate columns, no SNR mask",
        "excluded_ranges": {n: [float(p[ex, j].min()), float(p[ex, j].max())] for j, n in enumerate(("rho", "V", "k_io"))},
        "theta_ranges": {n: [float(problem.theta_params[:, j].min()), float(problem.theta_params[:, j].max())]
                         for j, n in enumerate(("rho", "V", "k_io"))},
        "theta_star": problem.theta_star_info,
        "excluded_by_k_io": {f"{k:g}": int(np.sum(ex_k)) for k in kio for ex_k in [~problem.theta_mask & (p[:, 2] == k)]},
    }


def write_outputs(problem, variant, G_max, n, result, opt, out_dir, config, space, elapsed):
    cols, (L, bad) = result["best"]
    det = problem.details(cols)
    if bool(bad) != bool(det["n_invalid"]) or (bad == 0 and abs(det["L"] - L) > 1e-9 * abs(L)):
        raise RuntimeError("Fast evaluator disagrees with core.diagnostics reference for the final protocol")
    folder = Path(out_dir) / variant / f"N{n}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [(problem.columns[c, 2], problem.columns[c, 1], problem.columns[c, 0])
            for c in sorted(cols, key=lambda c: (problem.columns[c, 1], problem.columns[c, 2]))]
    with open(folder / "best_protocol.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["b_s_mm2", "Delta_ms", "delta_ms"])
        w.writerows([[f"{b:g}", f"{D:g}", f"{d:g}"] for b, D, d in rows])
    with open(folder / "restarts.csv", "w", newline="") as fh:
        keys = [k for k in result["rows"][0] if k != "columns"] + ["protocol_b_Delta"]
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in result["rows"]:
            r = dict(r); cs = r.pop("columns")
            r["protocol_b_Delta"] = ";".join(f"{problem.columns[c,2]:g}@{problem.columns[c,1]:g}" for c in cs)
            w.writerow(r)
    finals = np.array([r["final_L"] for r in result["rows"]], float)
    fin = np.isfinite(finals)
    at_best = int(np.sum(fin & (finals <= L * (1 + 1e-6)))) if bad == 0 else 0
    others = np.sort(finals[fin & (finals > L * (1 + 1e-6))]) if bad == 0 else np.array([])
    agreement = dict(restarts=len(finals), finite_final_L=int(fin.sum()), reached_best_rel1e6=at_best,
                     second_best_distinct_L=float(others[0]) if len(others) else None)
    summary = dict(
        restart_agreement=agreement, variant=variant, objective=problem.objective, N=n, G_max_T_m=G_max, delta_ms=problem.delta_ms,
        candidates=len(space.allowed), theta_star_nodes=problem.n_theta, structural_excluded_nodes=int(len(problem.excluded)),
        n4_extra_excluded_nodes=(problem.theta_star_info or {}).get('excluded', 0),
        invalid_nodes_in_theta=int(det["n_invalid"]), feasible=bool(bad == 0),
        TE_s=det["TE_s"], sigma=det["sigma"], L_sum_trace=L,
        summed_crlb_variance=det["sum_var"], mean_unmasked_columns_per_node=det["mean_unmasked_columns_per_node"],
        protocol=[dict(b_s_mm2=float(b), Delta_ms=float(D), delta_ms=float(d), gradient_T_m=float(problem.gradient[c]))
                  for c, (b, D, d) in zip(sorted(cols, key=lambda c: (problem.columns[c, 1], problem.columns[c, 2])), rows)],
        one_swap_local_optimum_verified=aopt.verify_one_swap_optimum(space, result["score"], cols),
        restarts=[{k: v for k, v in r.items() if k != "columns"} for r in result["rows"]],
        scorer={"calls": result["score"].calls, "memo_hits": result["score"].hits, "unique_evaluations": len(result["score"].memo)},
        settings=dict(noise=config["noise"], evaluation=config["evaluation"], optimizer=opt),
        seconds=elapsed)
    (folder / "summary.json").write_text(json.dumps(clean(summary), indent=1))
    return summary


def feasibility_fraction(problem, space, n, m, rng):
    fin, bad = 0, []
    for _ in range(m):
        cols = rng.choice(space.allowed, n, replace=False)
        b = problem.evaluate(cols)[1]
        fin += b == 0; bad.append(b)
    return fin / m, int(min(bad)), float(np.median(bad))


def bmin_pipeline(config, b_min, output=None):
    """b >= b_min candidate set: structural Theta -> N=4 pilot (6 restarts) -> Theta* (only if N=4 is
    infeasible) -> full search N=4, 8, 16 (warm starts chain).  Writes <output>/V1_bmin<b>/ incl.
    config_used.json (carries b_min and the Theta* exclusion) for refine_aopt / --verify."""
    import copy
    config = copy.deepcopy(config)
    config["candidates"]["b_min_s_mm2"] = float(b_min)
    config.pop("theta_extra_exclusion", None)
    vdir = f"V1_bmin{int(b_min)}"
    out = Path(output or config["output"]); out = out if out.is_absolute() else REPO / out
    folder = out / vdir; folder.mkdir(parents=True, exist_ok=True)
    opt = dict(config["optimizer"])
    problem = aopt.AoptProblem(aopt_data.load_cache(config), config)
    theta_struct = int(problem.n_theta)
    space = aopt.Space(problem, problem.candidates(None))
    print(f"== {vdir}: {len(space.allowed)} candidates, structural Theta = {theta_struct}", flush=True)
    pilot = aopt.run_search(problem, space, 4, opt, opt["random_seed"], restarts=6, iterations=1500, label="N=4 pilot ")
    finals = [r["final_L"] for r in pilot["rows"]]
    feasible = any(math.isfinite(x) for x in finals)
    pilot_info = dict(restarts=6, iterations=1500, final_L=finals, final_invalid=[r["final_invalid"] for r in pilot["rows"]],
                      n4_feasible_on_structural_theta=feasible)
    if not feasible:
        protos = [[[float(problem.columns[c, 2]), float(problem.columns[c, 1])] for c in r["columns"]] for r in pilot["rows"]]
        extra = dict(rationale="non-identifiable at N=4 after MC debias; library-resolution limit", protocols=protos)
        problem._apply_extra_exclusion(extra, print)
        config["theta_extra_exclusion"] = extra
    (folder / "config_used.json").write_text(json.dumps(clean(config), indent=1))
    report = theta_report(problem)
    report.update(structural_theta_nodes=theta_struct, theta_star_nodes=int(problem.n_theta), n_candidates=int(len(space.allowed)),
                  b_min_s_mm2=float(b_min), n4_pilot=pilot_info)
    (folder / "theta.json").write_text(json.dumps(clean(report), indent=1))
    print(f"== structural Theta={theta_struct}, Theta*={problem.n_theta}, N=4 pilot feasible={feasible}", flush=True)
    rng_table, best_cols = [], {}
    for n in config["budgets"]:
        t = time.perf_counter()
        result = aopt.run_search(problem, space, n, opt, opt["random_seed"], label=f"{vdir} ", warm_base=best_cols.get(n // 2))
        s = write_outputs(problem, vdir, None, n, result, opt, out, config, space, time.perf_counter() - t)
        if s["feasible"]:
            best_cols[n] = result["best"][0]
        row = dict(N=n, L=s["L_sum_trace"], TE_ms=1e3 * s["TE_s"], restart_agreement=s["restart_agreement"],
                   protocol=" ".join(f"{p['b_s_mm2']:g}@{p['Delta_ms']:g}" for p in s["protocol"]),
                   seconds=time.perf_counter() - t)
        rng_table.append(row); print(dumps(row), flush=True)
    (folder / "run_table.json").write_text(json.dumps(clean(rng_table), indent=1))
    return rng_table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--budgets", nargs="+", type=int, default=None)
    ap.add_argument("--restarts", type=int, default=None)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="1 restart x 300 iterations (+ local search) per variant/N")
    ap.add_argument("--pilot-samples", type=int, default=5000)
    ap.add_argument("--b-min", type=float, default=None,
                    help="restrict candidates to b >= b_min and run the full b-min pipeline (output V1_bmin<b>)")
    ap.add_argument("--rician-min", type=float, default=None,
                    help="DIAGNOSTIC override of evaluation.rician_min (spec value 3.0; 0 disables the SNR mask)")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    if args.build_cache or not aopt_data.cache_path(config).exists():
        aopt_data.build_cache(config)
    if args.b_min is not None:
        return bmin_pipeline(config, args.b_min, args.output)
    if args.rician_min is not None:
        config["evaluation"]["rician_min"] = args.rician_min
    opt = dict(config["optimizer"])
    out = Path(args.output or config["output"] + ("_pilot" if args.pilot else ""))
    out = out if out.is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    restarts = 1 if args.pilot else args.restarts
    iterations = 300 if args.pilot else args.iterations
    problem = aopt.AoptProblem(aopt_data.load_cache(config), config)
    (out / "theta.json").write_text(json.dumps(clean(theta_report(problem)), indent=1))
    rng = np.random.default_rng(config["optimizer"]["random_seed"] + 7)
    table = []
    best_cols = {}   # (variant, N) -> best columns, used as the warm base for 2N
    for variant in args.variants or list(config["candidates"]["variants"]):
        G_max = config["candidates"]["variants"][variant]["G_max_T_m"]
        space = aopt.Space(problem, problem.candidates(G_max))
        print(f"== {variant}: G_max={G_max}  candidates={len(space.allowed)}", flush=True)
        for n in args.budgets or config["budgets"]:
            t = time.perf_counter()
            row = dict(variant=variant, N=n, candidates=len(space.allowed))
            if args.pilot:
                row["feasible_fraction_random"], row["min_invalid_random"], row["median_invalid_random"] = \
                    feasibility_fraction(problem, space, n, args.pilot_samples, rng)
                e0, t0 = problem.evals, problem.eval_time
            result = aopt.run_search(problem, space, n, opt, opt["random_seed"], restarts=restarts,
                                     iterations=iterations, label=f"{variant} ",
                                     warm_base=best_cols.get((variant, n // 2)))
            elapsed = time.perf_counter() - t
            s = write_outputs(problem, variant, G_max, n, result, opt, out, config, space, elapsed)
            if s["feasible"]:
                best_cols[(variant, n)] = result["best"][0]
            row.update(L=s["L_sum_trace"], invalid=s["invalid_nodes_in_theta"], TE_ms=1e3 * s["TE_s"], seconds=elapsed,
                       protocol=" ".join(f"{p['b_s_mm2']:g}@{p['Delta_ms']:g}" for p in s["protocol"]),
                       one_swap_verified=s["one_swap_local_optimum_verified"],
                       local_passes=result["rows"][0]["local_passes"])
            if args.pilot:
                row["ms_per_eval"] = 1e3 * (problem.eval_time - t0) / max(1, problem.evals - e0)
            table.append(row)
            print(dumps(row), flush=True)
    (out / "run_table.json").write_text(json.dumps(clean(table), indent=1))
    return table


def verify(config_path=DEFAULT_CONFIG, output=None, variant="V1"):
    """Fresh, cache-free-of-scores numpy re-evaluation of each written best protocol (np.linalg.inv per
    node, straight from the raw J / signal / Var(J) arrays; independent of G, kernels and scorer)."""
    config = json.loads(Path(config_path).read_text())
    cache = aopt_data.load_cache(config)
    problem = aopt.AoptProblem(cache, config, log=lambda *a, **k: None)
    out = Path(output or config["output"]); out = out if out.is_absolute() else REPO / out
    noise, ev = config["noise"], config["evaluation"]
    cache = problem._cache                    # candidate-filtered raw arrays
    cols_all = cache["columns"]
    th = problem.theta
    report = {}
    for folder in sorted((out / variant).glob("N*")):
        n = int(folder.name[1:])
        proto = np.loadtxt(folder / "best_protocol.csv", delimiter=",", skiprows=1, ndmin=2)
        ids = [int(np.flatnonzero((cols_all[:, 2] == b) & (cols_all[:, 1] == D) & (cols_all[:, 0] == d))[0])
               for b, D, d in proto]
        te = (proto[:, 1].max() + proto[:, 2].max() + 10.0) / 1000.0
        sigma = math.exp((te - noise["TE_ref_s"]) / noise["T2_s"]) / noise["SNR_ref"]
        F = np.zeros((len(th), 3, 3))
        for c in ids:
            J = cache["J"][c][th].astype(float); f = cache["signal"][c][th].astype(float)
            var = sigma ** 2 * (1 + f ** 2 / 4)
            m = np.sqrt(f ** 2 + 2 * sigma ** 2); a = f / m
            M = a[:, None, None] ** 2 * (J[:, :, None] * J[:, None, :])
            for k in range(3):
                M[:, k, k] -= a ** 2 * cache["varj"][c][th][:, k]
            F += M / var[:, None, None]
        inv = np.linalg.inv(F)
        eig = np.linalg.eigvalsh(F)
        finite = bool(np.all(np.isfinite(inv)))
        kref = problem.kref
        scaled_min = np.linalg.eigvalsh(F * np.stack([np.ones_like(kref), np.ones_like(kref), kref], 1)[:, :, None]
                                        * np.stack([np.ones_like(kref), np.ones_like(kref), kref], 1)[:, None, :])
        pd = finite and bool(np.all(eig[:, 0] > 0) and np.all(scaled_min[:, 0] > ev["pd_rtol"] * np.abs(scaled_min).max(1)))
        diag = np.einsum("nii->ni", inv)
        summ = json.loads((folder / "summary.json").read_text())
        objective = summ.get("objective", "native")
        values = dict(native=float(np.trace(inv, axis1=1, axis2=2).sum()) if pd else math.inf,
                      relative=float((diag[:, 0] + diag[:, 1] + diag[:, 2] / kref ** 2).sum()) if pd else math.inf,
                      logdet=float(np.linalg.slogdet(inv)[1].sum()) if pd else math.inf)
        L = values[objective]
        L_saved = summ["L_sum_trace"]
        report[f"N{n}"] = dict(
            N_columns=len(ids), unique_b_Delta=len({(r[0], r[1]) for r in proto}), delta_all_4=bool(np.all(proto[:, 2] == 4)),
            TE_ms=te * 1e3, TE_matches_summary=abs(te - summ["TE_s"]) < 1e-12, objective=objective, L=L, L_saved=L_saved,
            all_objectives=values, L_rel_diff=abs(L - L_saved) / abs(L) if pd else None, all_nodes_PD_finite=pd, n_theta=int(len(th)),
            summed_crlb_variance=dict(zip(PARAMS, map(float, diag.sum(0)))),
            protocol_b_Delta=[(float(r[0]), float(r[1])) for r in proto])
    (out / variant / "verification.json").write_text(json.dumps(clean(report), indent=1))
    return report


if __name__ == "__main__":
    import sys
    if "--verify" in sys.argv:
        vp = argparse.ArgumentParser()
        vp.add_argument("--verify", action="store_true")
        vp.add_argument("--config", default=str(DEFAULT_CONFIG))
        vp.add_argument("--vdir", default="V1")
        va = vp.parse_args()
        print(json.dumps(clean(verify(va.config, None, va.vdir)), indent=1))
    else:
        main()
