"""Refinement of the aopt best protocols: iterated local search (+ exhaustive 2-swap check at N=4).

Same objective, Theta*, noise model and constraints as `run_aopt`; only the search is extended.

    python -m analysis.adaptive_protocol.refine_aopt            # N = 4, 8, 16 in that order
    python -m analysis.adaptive_protocol.run_aopt --verify      # fresh numpy check afterwards
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np

from . import aopt, aopt_data
from .aopt_data import DEFAULT_CONFIG
from .core import REPO, clean

BUDGET_MIN = {4: 10, 8: 20, 16: 60}


def read_starts(problem, folder, n):
    """Current best protocol + top-3 distinct restart optima (by final L, distinct protocol and L)."""
    summ = json.loads((folder / "summary.json").read_text())
    best = tuple(sorted(problem.protocol_ids([(p["b_s_mm2"], p["Delta_ms"]) for p in summ["protocol"]])))
    starts, seen_L = [best], [summ["L_sum_trace"]]
    rows = list(csv.DictReader(open(folder / "restarts.csv")))
    rows = [r for r in rows if r["final_L"] not in ("+inf", "inf", "")]
    rows.sort(key=lambda r: float(r["final_L"]))
    for r in rows:
        L = float(r["final_L"])
        cols = tuple(sorted(problem.protocol_ids([tuple(map(float, x.split("@"))) for x in r["protocol_b_Delta"].split(";")])))
        if cols in starts or any(abs(L - x) <= 1e-6 * x for x in seen_L):
            continue
        starts.append(cols); seen_L.append(L)
        if len(starts) == 4:
            break
    return starts, summ


def perturb(space, cols, rng, n, opt):
    k = int(rng.integers(2, max(3, n // 4) + 1))
    cur = tuple(cols)
    for _ in range(k):
        cur = space.swap_nearby(cur, rng, opt["nearby_b_steps"], opt["nearby_Delta_steps"]) \
            if rng.random() < 0.5 else space.swap_random(cur, rng)
    return cur, k


def ils(problem, space, score, starts, n, opt, rng, budget_s, patience=60, log=print):
    t0 = time.perf_counter()
    best = None
    stats = dict(perturbations=0, improvements=0, chains=[])
    history = []
    for ci, st in enumerate(starts):
        remaining = budget_s - (time.perf_counter() - t0)
        if remaining <= 0:
            stats["chains"].append(dict(chain=ci, skipped="wall budget exhausted")); continue
        chain_deadline = time.perf_counter() + remaining / (len(starts) - ci)
        cur, cur_s, _, _ = aopt.local_search(space, score, st, opt["max_local_passes"], rng)
        chain = dict(chain=ci, start_L=cur_s[0], perturbations=0, improvements=0)
        if best is None or aopt.better(cur_s, best[1]):
            best = (cur, cur_s)
        non_imp, reason = 0, None
        while True:
            if time.perf_counter() > chain_deadline:
                reason = "wall_budget"; break
            if non_imp >= patience:
                reason = f"{patience}_consecutive_non_improving"; break
            prop, k = perturb(space, cur, rng, n, opt)
            cand, cand_s, _, _ = aopt.local_search(space, score, prop, opt["max_local_passes"], rng)
            chain["perturbations"] += 1; stats["perturbations"] += 1
            if aopt.better(cand_s, cur_s):
                cur, cur_s, non_imp = cand, cand_s, 0
                chain["improvements"] += 1; stats["improvements"] += 1
                history.append(dict(t=time.perf_counter() - t0, chain=ci, L=cur_s[0], k=k))
                log(f"  ILS N={n} chain {ci} [{time.perf_counter()-t0:.0f}s] improvement L={cur_s[0]:.8g} "
                    f"(k={k}, pert {chain['perturbations']})", flush=True)
                if aopt.better(cur_s, best[1]):
                    best = (cur, cur_s)
            else:
                non_imp += 1
        chain.update(final_L=cur_s[0], stop_reason=reason)
        stats["chains"].append(chain)
        log(f"  ILS N={n} chain {ci} done: {chain['start_L']:.8g} -> {cur_s[0]:.8g} "
            f"({chain['perturbations']} pert, {chain['improvements']} imp, {reason})", flush=True)
    stats["history"] = history
    stats["seconds"] = time.perf_counter() - t0
    walls = [c.get("stop_reason") for c in stats["chains"]]
    stats["stop_reason"] = ("wall_budget" if "wall_budget" in walls or any("skipped" in c for c in stats["chains"])
                            else f"{patience}_consecutive_non_improving (all {len(starts)} chains)")
    return best, stats


def two_swap_check(problem, space, cols, cur_L, log=print):
    """All pairs of columns x all pairs of unused candidates.  Returns (best_cols, best_L, n_evals, n_improving)."""
    cols = tuple(sorted(cols))
    unused = space.unused(cols)
    pairs_unused = list(itertools.combinations(unused, 2))
    best, best_L, n_ev, n_imp = None, cur_L, 0, 0
    t0 = time.perf_counter()
    for keep_pair_idx, drop in enumerate(itertools.combinations(range(len(cols)), 2)):
        kept = [c for i, c in enumerate(cols) if i not in drop]
        for a, b in pairs_unused:
            L, bad = problem.evaluate(kept + [a, b])
            n_ev += 1
            if bad == 0 and L < cur_L - 1e-12 * abs(cur_L):
                n_imp += 1
                if L < best_L:
                    best, best_L = tuple(sorted(kept + [a, b])), L
        log(f"  2-swap: column-pair {keep_pair_idx+1}/6 done, {n_ev} evals, {time.perf_counter()-t0:.0f}s, "
            f"improving so far {n_imp}", flush=True)
    return best, best_L, n_ev, n_imp


def save(problem, space, score, folder, cols, summ, refinement):
    det = problem.details(cols)
    L, bad = problem.evaluate(cols)
    if bad or abs(det["L"] - L) > 1e-9 * L:
        raise RuntimeError("fast evaluator disagrees with diagnostics on refined protocol")
    order = sorted(cols, key=lambda c: (problem.columns[c, 1], problem.columns[c, 2]))
    with open(folder / "best_protocol.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["b_s_mm2", "Delta_ms", "delta_ms"])
        w.writerows([[f"{problem.columns[c,2]:g}", f"{problem.columns[c,1]:g}", f"{problem.columns[c,0]:g}"] for c in order])
    summ.update(
        TE_s=det["TE_s"], sigma=det["sigma"], L_sum_trace=L, invalid_nodes_in_theta=0, feasible=True,
        summed_crlb_variance=det["sum_var"], mean_unmasked_columns_per_node=det["mean_unmasked_columns_per_node"],
        protocol=[dict(b_s_mm2=float(problem.columns[c, 2]), Delta_ms=float(problem.columns[c, 1]),
                       delta_ms=float(problem.columns[c, 0]), gradient_T_m=float(problem.gradient[c])) for c in order],
        one_swap_local_optimum_verified=aopt.verify_one_swap_optimum(space, score, cols),
        refinement=refinement)
    (folder / "summary.json").write_text(json.dumps(clean(summ), indent=1))
    return L, det


def refine_one(problem, space, folder, n, opt, budget_s, patience, do_two_swap, log=print):
    """ILS from the best + top-3 distinct restart optima, then (N=4, optional) exhaustive 2-swap checks;
    overwrites best_protocol.csv / summary.json when L improved and always adds summary['refinement']."""
    rng = np.random.default_rng(opt["random_seed"] + 31337 + n)
    score = aopt.Scorer(problem)
    starts, summ = read_starts(problem, folder, n)
    L0 = summ["L_sum_trace"]
    log(f"== N={n}: pre-refinement best L={L0:.10g}; ILS from {len(starts)} starts (budget {budget_s/60:.1f} min)", flush=True)
    (best, best_s), stats = ils(problem, space, score, starts, n, opt, rng, budget_s, patience)
    refinement = dict(start_L=L0, ils_final_L=best_s[0], ils_perturbations=stats["perturbations"],
                      ils_improvements=stats["improvements"], ils_stop_reason=stats["stop_reason"],
                      ils_chains=stats["chains"], ils_improvement_log=stats["history"],
                      ils_seconds=stats["seconds"], n_start_protocols=len(starts), ils_patience=patience,
                      ils_budget_s=budget_s,
                      perturbation="k~U{2..max(3,N//4)} swaps, 50% nearby / 50% any-candidate; accept if L improves")
    if n == 4 and do_two_swap:
        checks = []
        for rep in range(2):
            b2, L2, n_ev, n_imp = two_swap_check(problem, space, best, best_s[0])
            checks.append(dict(round=rep + 1, evaluations=n_ev, improving_2swaps=n_imp, best_2swap_L=L2 if b2 else None))
            log(f"  N=4 2-swap round {rep+1}: {n_ev} evals, {n_imp} improving, "
                f"{'best L=%.10g' % L2 if b2 else 'none improve'}", flush=True)
            if b2 is None:
                break
            best, best_s, _, _ = aopt.local_search(space, score, b2, opt["max_local_passes"], rng)
            if rep == 1:
                break
        refinement["two_swap_checks"] = checks
        refinement["two_swap_any_improvement"] = any(c["improving_2swaps"] for c in checks)
    refinement["final_L"] = best_s[0]
    refinement["relative_improvement_pct"] = 100.0 * (L0 - best_s[0]) / abs(L0)
    if best_s[0] < L0 - 1e-12 * abs(L0):
        L, det = save(problem, space, score, folder, best, summ, refinement)
        log(f"  N={n}: IMPROVED {L0:.10g} -> {L:.10g} ({refinement['relative_improvement_pct']:.4f}%)", flush=True)
    else:
        summ["refinement"] = refinement
        (folder / "summary.json").write_text(json.dumps(clean(summ), indent=1))
        log(f"  N={n}: no improvement over {L0:.10g}", flush=True)
    return refinement


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--vdir", default="V1", help="output sub-folder, e.g. V1_bmin1000 (use its config_used.json)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="multiply the wall budgets (testing)")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--skip-two-swap", action="store_true")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    opt = dict(config["optimizer"])
    out = Path(config["output"]); out = out if out.is_absolute() else REPO / out
    problem = aopt.AoptProblem(aopt_data.load_cache(config), config)
    space = aopt.Space(problem, problem.candidates(None))
    for n in args.budgets:
        refine_one(problem, space, out / args.vdir / f"N{n}", n, opt,
                   BUDGET_MIN[n] * 60 * args.time_scale, args.patience, not args.skip_two_swap)


if __name__ == "__main__":
    main()
