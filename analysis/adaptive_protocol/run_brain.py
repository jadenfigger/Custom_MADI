"""Brain-region, b >= 1000 design runs under three objectives (O1 native, O2 relative, O3 D-optimal).

    python -m analysis.adaptive_protocol.run_brain --region-json <brain_region_nodes.json>   # full pipeline
    python -m analysis.adaptive_protocol.run_brain --compare                                  # comparison tables only
    python -m analysis.adaptive_protocol.run_aopt --verify --config <out>/config_used.json --vdir O1   # per objective

Pipeline: copy region -> Theta_R (structural PD with all candidates, in region) -> N=4 pilot (6 restarts per
objective, 18 optima) -> Theta_R* = Theta_R minus union of the pilots' non-PD nodes (one common set) ->
per objective, N = 4, 8, 16: restarts + annealing + 1-swap descent, ILS refinement, N=4 exhaustive 2-swap.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from . import aopt, aopt_data, refine_aopt
from .core import REPO, clean, dumps
from .run_aopt import theta_report, write_outputs

DEFAULT = Path(__file__).with_name("config_aopt_brain_b1000.json")


def out_dir(config):
    p = Path(config["output"]); return p if p.is_absolute() else REPO / p


def build_problem(config_path):
    config = json.loads(Path(config_path).read_text())
    return config, aopt.AoptProblem(aopt_data.load_cache(config), config)


def pipeline(config, region_json, objectives, budgets, restarts, resume):
    out = out_dir(config); out.mkdir(parents=True, exist_ok=True)
    region_path = out / "region.json"
    if region_json:
        src = json.loads(Path(region_json).read_text())
        keep = {k: src[k] for k in ("description", "units", "bounds", "bounds_rationale", "grid", "n_in_region",
                                    "in_region_node_indices") if k in src}
        keep["source_file"] = str(region_json)
        region_path.write_text(json.dumps(keep))
    opt = dict(config["optimizer"])
    opt_restarts = restarts or opt["restarts"]
    used_path = out / "config_used.json"
    if resume and used_path.exists():
        config = json.loads(used_path.read_text())
        problem = aopt.AoptProblem(aopt_data.load_cache(config), config)
        print("resumed from config_used.json", flush=True)
    else:
        problem = aopt.AoptProblem(aopt_data.load_cache(config), config)
        theta_R = int(problem.n_theta)
        space = aopt.Space(problem, problem.candidates(None))
        print(f"== region nodes {problem.region_info['n_region_nodes']}, Theta_R={theta_R}, "
              f"{len(space.allowed)} candidates", flush=True)
        protos, pilots = [], {}
        for k_obj, (name, obj) in enumerate(config["objectives"].items()):
            problem.objective = obj
            r = aopt.run_search(problem, space, 4, opt, opt["random_seed"] + 17 * k_obj, restarts=6,
                                iterations=1500, label=f"pilot {name} ")
            pilots[name] = dict(objective=obj, final=[x["final_L"] for x in r["rows"]],
                                final_invalid=[x["final_invalid"] for x in r["rows"]])
            protos += [[[float(problem.columns[c, 2]), float(problem.columns[c, 1])] for c in x["columns"]] for x in r["rows"]]
        problem.objective = "native"
        extra = dict(rationale="non-identifiable at N=4 after MC debias; library-resolution limit", protocols=protos)
        problem._apply_extra_exclusion(extra, print)
        config = copy.deepcopy(config); config["theta_extra_exclusion"] = extra
        used_path.write_text(json.dumps(clean(config), indent=1))
        rep = theta_report(problem)
        rep.update(theta_R_nodes=theta_R, theta_R_star_nodes=int(problem.n_theta), n_region_nodes=problem.region_info["n_region_nodes"],
                   region=problem.region_info, n_candidates=int(len(space.allowed)), n4_pilots=pilots,
                   structural_theta_all_nodes=problem.n_theta_structural_all_nodes)
        (out / "theta.json").write_text(json.dumps(clean(rep), indent=1))
        print(f"== Theta_R={theta_R}, Theta_R*={problem.n_theta}", flush=True)
    space = aopt.Space(problem, problem.candidates(None))
    budget_min = {int(k): v for k, v in opt["ils_budget_min"].items()}
    table = []
    for name, obj in config["objectives"].items():
        if objectives and name not in objectives:
            continue
        problem.objective = obj
        best_cols = {}
        for n in budgets:
            folder = out / name / f"N{n}"
            if resume and (folder / "summary.json").exists() and "refinement" in json.loads((folder / "summary.json").read_text()):
                s = json.loads((folder / "summary.json").read_text())
                best_cols[n] = tuple(sorted(problem.protocol_ids([(p["b_s_mm2"], p["Delta_ms"]) for p in s["protocol"]])))
                print(f"-- {name} N={n}: already done (resume)", flush=True); continue
            t = time.perf_counter()
            o = dict(opt, restarts=opt_restarts)
            result = aopt.run_search(problem, space, n, o, opt["random_seed"], label=f"{name} ", warm_base=best_cols.get(n // 2))
            s = write_outputs(problem, name, None, n, result, o, out, config, space, time.perf_counter() - t)
            print(f"-- {name} N={n}: search done L={s['L_sum_trace']:.8g} feasible={s['feasible']} "
                  f"({time.perf_counter()-t:.0f}s); refining", flush=True)
            if not s["feasible"]:
                raise RuntimeError(f"{name} N={n}: no feasible protocol found on Theta_R*")
            refine_aopt.refine_one(problem, space, folder, n, opt, budget_min[n] * 60, opt["ils_patience"], True)
            s = json.loads((folder / "summary.json").read_text())
            best_cols[n] = tuple(sorted(problem.protocol_ids([(p["b_s_mm2"], p["Delta_ms"]) for p in s["protocol"]])))
            table.append(dict(objective=name, N=n, L=s["L_sum_trace"], seconds=time.perf_counter() - t))
            print(dumps(table[-1]), flush=True)
    return problem


def protocols(out, config):
    """{(objective, N): sorted candidate ids} from the written best_protocol.csv files."""
    res = {}
    for name in config["objectives"]:
        for n in (4, 8, 16):
            f = out / name / f"N{n}" / "best_protocol.csv"
            if f.exists():
                yield (name, n), np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)


def compare(config_path):
    config, problem = build_problem(config_path)
    out = out_dir(config)
    space = aopt.Space(problem, problem.candidates(None))
    objs = config["objectives"]
    rows, preset_rows = [], []
    # preset nodes: nearest complete-stencil node, else nearest member of Theta_R* (Substrate-style normalised distance)
    allp = problem.all_node_params
    th = problem.theta
    def coords(p):
        q = np.array(p, float, copy=True); q[..., :2] = np.log(q[..., :2]); return q
    scale = np.ptp(coords(problem.theta_params), axis=0); scale[scale == 0] = 1
    presets = {}
    for pname, tgt in config["presets"].items():
        d_all = np.sum(((coords(allp) - coords(np.array(tgt))) / scale) ** 2, axis=1)
        g = int(np.argmin(d_all))
        in_star = bool(np.any(th == g))
        d_star = np.sum(((coords(problem.theta_params) - coords(np.array(tgt))) / scale) ** 2, axis=1)
        loc = int(np.argmin(d_star))
        presets[pname] = dict(target=tgt, nearest_overall_global_index=g, nearest_overall_params=allp[g].tolist(),
                              nearest_overall_in_theta_star=in_star, used_local=loc, used_global_index=int(th[loc]),
                              used_params=problem.theta_params[loc].tolist())
    (out / "presets_nodes.json").write_text(json.dumps(clean(presets), indent=1))
    for (name, n), proto in protocols(out, config):
        cols = problem.protocol_ids([(b, D) for b, D, d in proto])
        vals = {}
        for oname, obj in objs.items():
            problem.objective = obj
            vals[oname] = problem.evaluate(cols)[0]
        problem.objective = "native"
        det = problem.details(cols)
        rel = det["diag"]["relative_crlb_sd"]               # (n, 3): SD(ln rho), SD(ln V), SD(k_io)/max(k_io,5)
        med = np.median(rel, axis=0)
        rows.append(dict(protocol=f"{name}_N{n}", optimized_for=name, N=n, **{f"{o}_{objs[o]}": vals[o] for o in objs},
                         median_SD_ln_rho=med[0], median_SD_ln_V=med[1], median_relSD_k_io=med[2],
                         TE_ms=1e3 * det["TE_s"], max_b=float(proto[:, 0].max()), n_cols_b_ge_3000=int((proto[:, 0] >= 3000).sum()),
                         n_cols_b_eq_1000=int((proto[:, 0] == 1000).sum()),
                         protocol_b_at_Delta=" ".join(f"{b:g}@{D:g}" for b, D, d in sorted(proto.tolist(), key=lambda r: (r[1], r[0])))))
        for pname, info in presets.items():
            r = rel[info["used_local"]]
            preset_rows.append(dict(protocol=f"{name}_N{n}", preset=pname, node_rho=info["used_params"][0], node_V=info["used_params"][1],
                                    node_k_io=info["used_params"][2], nearest_overall_in_theta_star=info["nearest_overall_in_theta_star"],
                                    SD_ln_rho=r[0], SD_ln_V=r[1], relSD_k_io=r[2]))
    for fname, data in (("comparison.csv", rows), ("presets_comparison.csv", preset_rows)):
        if data:
            with open(out / fname, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    return rows, preset_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT))
    ap.add_argument("--region-json", default=None)
    ap.add_argument("--objectives", nargs="+", default=None)
    ap.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--restarts", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args(argv)
    if args.compare:
        out = out_dir(json.loads(Path(args.config).read_text()))
        used = out / "config_used.json"
        compare(used if used.exists() else args.config)
        return
    config = json.loads(Path(args.config).read_text())
    pipeline(config, args.region_json, args.objectives, args.budgets, args.restarts, args.resume)


if __name__ == "__main__":
    main()
