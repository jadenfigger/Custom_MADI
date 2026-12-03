"""Old-library vs remediated-library comparison tables -> outputs/oldlib_vs_newlib.md (+ .json).

Reads existing fits only (no fitting).  Same tissue exclusion as make_sigopt_outputs.py
(mask, b0 > 0, ADC <= 1.5e-3, region labels).  Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_delta_comparison/oldlib_vs_newlib.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_sigopt_outputs as mso  # noqa: E402

FITS, OUT = mso.FITS, mso.OUT
REG = ["Cortical GM", "Cerebral WM", "Thalamus", "Caudate", "Putamen", "Hippocampus",
       "Cerebellar cortex", "Cerebellar WM", "Brainstem"]
RESID_REG = ["Cortical GM", "Cerebral WM", "Thalamus", "Caudate", "Putamen", "Hippocampus"]
VI_CLAMP = 0.78
EDGE_FRAC = 0.05
OLD_GRID = {"rho": (1e5, 3e6), "V": (0.19, 9.0), "kio": (1.0, 100.0)}  # old grid min/max
PNAME = {"kio": "k_io", "rho": "rho", "V": "V", "vi": "v_i"}


def load(path):
    return mso.load_ras(path)[0]


def bayes_maps(folder):
    d = FITS / folder
    return {"kio": load(d / "kio_mean.nii.gz"), "rho": load(d / "rho_mean.nii.gz"),
            "V": load(d / "V_mean.nii.gz"), "vi": load(d / "vi_map.nii.gz")}


def map_maps(folder):
    d = FITS / folder
    return {"kio": load(d / "kio_map.nii.gz"), "rho": load(d / "rho_map.nii.gz"),
            "V": load(d / "V_map.nii.gz"), "vi": load(d / "vi_map.nii.gz"),
            "res": load(d / "residual_map.nii.gz")}


def fmt_cell(v, p):
    if p == "kio":
        return f"{v:.0f}"
    if p == "rho":
        return f"{v / 1e6:.2f}"
    return f"{v:.2f}"


def main():
    mask = mso.load_ras(mso.MASK)[0] > 0
    seg = np.rint(load(mso.SEG)).astype(np.int32)
    b0 = mso.load_ras(mso.DWI19, 0)[0]
    s1500 = mso.load_ras(mso.DWI19, 1)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(b0 / s1500) / 1500.0
    ok_adc = (b0 > 0) & (s1500 > 0) & np.isfinite(adc) & (adc <= mso.ADC_MAX)
    keep = mask & (b0 > 0) & ok_adc
    sel = {r: np.isin(seg, mso.REGIONS[r]) & keep for r in mso.REGIONS}
    med = mso.med
    res = {}

    # ------------------------------------------------------------ A8 / A1 / A2 old vs new
    arms = {"A8_all": REG, "A1_D19": ["Cortical GM", "Cerebral WM"], "A2_D49": ["Cortical GM", "Cerebral WM"]}
    sbs = {}
    lines_sbs = []
    for arm, regs in arms.items():
        new = bayes_maps(f"{arm}_bayes_sigopt")
        old = bayes_maps(f"{arm}_bayes_sigopt_oldlib")
        sbs[arm] = (new, old)
        lines_sbs += [f"### {arm} (Bayes, sigma_m 0.010934): cells are old / new (old/new ratio)", "",
                      "| Region | N | k_io (1/s) | rho (10^6/uL) | V (pL) | v_i |", "|---|---|---|---|---|---|"]
        for r in regs:
            s = sel[r]
            cells = []
            for p in ("kio", "rho", "V", "vi"):
                o, n = med(old[p][s]), med(new[p][s])
                cells.append(f"{fmt_cell(o, p)} / {fmt_cell(n, p)} ({o / n:.2f})")
                res.setdefault("sidebyside", {}).setdefault(arm, {}).setdefault(r, {})[p] = {"old": o, "new": n}
            lines_sbs.append(f"| {r} | {int(s.sum())} | " + " | ".join(cells) + " |")
        lines_sbs.append("")

    # ------------------------------------------------------------ 3(a) residuals
    mn, mo = map_maps("A8_all_map"), map_maps("A8_all_map_oldlib")
    rn = np.sqrt(mn["res"] / 6.0)
    ro = np.sqrt(mo["res"] / 6.0)
    ra = ["| Region | N | median RMS/dof, old lib | median RMS/dof, new lib | ratio old/new | fraction old SSE < new SSE | fraction tied |",
          "|---|---|---|---|---|---|---|"]
    for r in RESID_REG:
        s = sel[r] & np.isfinite(mn["res"]) & np.isfinite(mo["res"])
        better = float(np.mean(mo["res"][s] < mn["res"][s]))
        tie = float(np.mean(mo["res"][s] == mn["res"][s]))
        a, b = med(ro[s]), med(rn[s])
        ra.append(f"| {r} | {int(s.sum())} | {a:.5f} | {b:.5f} | {a / b:.3f} | {better:.3f} | {tie:.3f} |")
        res.setdefault("residual", {})[r] = {"n": int(s.sum()), "old": a, "new": b, "frac_old_better": better, "frac_tie": tie}

    # ------------------------------------------------------------ 3(b) clamped exposure
    bn, bo = sbs["A8_all"]
    rb = [f"| Region | N | MAP v_i > {VI_CLAMP}, old lib | Bayes mean v_i > {VI_CLAMP}, old lib | MAP v_i > {VI_CLAMP}, new lib | Bayes mean v_i > {VI_CLAMP}, new lib |",
          "|---|---|---|---|---|---|"]
    for r in ("Cortical GM", "Cerebral WM"):
        s = sel[r]
        f = lambda a: float(np.mean(a[s] > VI_CLAMP))
        v = [f(mo["vi"]), f(bo["vi"]), f(mn["vi"]), f(bn["vi"])]
        rb.append(f"| {r} | {int(s.sum())} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        res.setdefault("clamped", {})[r] = dict(zip(["map_old", "bayes_old", "map_new", "bayes_new"], v))

    # ------------------------------------------------------------ 3(c) edge railing
    def edge_cols(a, p, s, mode):
        lo, hi = OLD_GRID[p]
        x = a[s]
        x = x[np.isfinite(x)]
        if mode == "range":
            tl, th = lo + EDGE_FRAC * (hi - lo), hi - EDGE_FRAC * (hi - lo)
            return float(np.mean(x <= tl)), float(np.mean(x >= th))
        return float(np.mean(x <= lo * (1 + EDGE_FRAC))), float(np.mean(x >= hi * (1 - EDGE_FRAC)))

    arm_list = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
    edges = {}
    for mode in ("range", "rel"):
        tbl = ["| Region | Arm | k_io low / high | rho low / high | V low / high |", "|---|---|---|---|---|"]
        for r in ("Cortical GM", "Cerebral WM"):
            for arm in arm_list:
                m = sbs[arm][1] if arm in sbs else bayes_maps(f"{arm}_bayes_sigopt_oldlib")
                cells = []
                for p in ("kio", "rho", "V"):
                    lo, hi = edge_cols(m[p], p, sel[r], mode)
                    cells.append(f"{100 * lo:.1f}% / {100 * hi:.1f}%")
                    edges.setdefault(mode, {}).setdefault(r, {}).setdefault(arm, {})[p] = [lo, hi]
                tbl.append(f"| {r} | {arm} | " + " | ".join(cells) + " |")
        edges[mode + "_table"] = tbl
    mp = ["| Region | N | k_io = 1 / = 100 | rho = 1e5 / = 3e6 | V = 0.19 / = 9 |", "|---|---|---|---|---|"]
    for r in ("Cortical GM", "Cerebral WM"):
        s = sel[r]
        cells = []
        for p, key in (("kio", "kio"), ("rho", "rho"), ("V", "V")):
            lo, hi = OLD_GRID[key]
            x = mo[p][s]
            a = float(np.mean(np.isclose(x, lo, rtol=1e-9, atol=1e-12)))
            b = float(np.mean(np.isclose(x, hi, rtol=1e-9, atol=1e-12)))
            cells.append(f"{100 * a:.1f}% / {100 * b:.1f}%")
            res.setdefault("map_edges", {}).setdefault(r, {})[p] = [a, b]
        mp.append(f"| {r} | {int(s.sum())} | " + " | ".join(cells) + " |")
    # also new-library posterior-mean rho above the old rho max, for context
    ctx = ["| Region | Arm | fraction new-library posterior-mean rho > 3e6 |", "|---|---|---|"]
    for r in ("Cortical GM", "Cerebral WM"):
        for arm in arm_list:
            m = sbs[arm][0] if arm in sbs else bayes_maps(f"{arm}_bayes_sigopt")
            f = float(np.mean(m["rho"][sel[r]] > 3e6))
            ctx.append(f"| {r} | {arm} | {100 * f:.1f}% |")
            res.setdefault("new_rho_above_3e6", {}).setdefault(r, {})[arm] = f

    # ------------------------------------------------------------ 3(d) sensitivity
    fold = {"old lib, vi 0.40-0.95 (unrestricted)": "A8_all_bayes_sigopt_oldlib",
            "old lib, --vi-max 0.78": "A8_all_bayes_sigopt_oldlib_vi078",
            "new lib, --vi-max 0.78 --rho-max 3e6": "A8_all_bayes_sigopt_vi078_rho3e6",
            "new lib, unrestricted (vi <= 0.99)": "A8_all_bayes_sigopt"}
    sens_maps = {k: bayes_maps(v) for k, v in fold.items()}
    sn = ["| Region | N | Fit | k_io | rho (10^6/uL) | V (pL) | v_i | rel SD k_io / rho / V |", "|---|---|---|---|---|---|---|---|"]
    for r in ("Cortical GM", "Cerebral WM", "Thalamus"):
        s = sel[r]
        for k, v in fold.items():
            m = sens_maps[k]
            d = FITS / v
            sd = {p: load(d / f"{p}_std.nii.gz") for p in ("kio", "rho", "V")}
            rs = " / ".join(f"{100 * mso.rel_sd(m[p], sd[p], s):.0f}%" for p in ("kio", "rho", "V"))
            vals = [med(m[p][s]) for p in ("kio", "rho", "V", "vi")]
            sn.append(f"| {r} | {int(s.sum())} | {k} | {vals[0]:.1f} | {vals[1] / 1e6:.3f} | {vals[2]:.3f} | {vals[3]:.3f} | {rs} |")
            res.setdefault("sensitivity", {}).setdefault(r, {})[k] = dict(zip(["kio", "rho", "V", "vi"], vals))

    md = [
        "# OLD library (madi_dense_universal.npz) vs remediated library, CDMD sub-001 ses-01",
        "",
        "Old fits: `<arm>_bayes_sigopt_oldlib` / `A8_all_map_oldlib` against `data/libraries/madi_cdmd_d8_D19-49_oldlib.npz` "
        "(same pairs, b-targets, log-PCHIP, accept-b-min 2500; Bayes weights = d_rho*dV*dk_io, uniform in physical rho, V, k_io). "
        "New fits: `<arm>_bayes_sigopt` / `A8_all_map` against `data/libraries/madi_cdmd_d8_D19-49.npz` (remediated). "
        "All other fit settings identical (sigma_m 0.010934, fixed S0, linear residual, default v_i limits 0.40-0.99, no free water, "
        "cpu, prescanner_averaged). Old grid: rho 1e5-3e6, V 0.19-9 pL, k_io 1-100 /s, v_i 0.40-0.95 (library limit).",
        "",
        "Voxels: brain mask, b0 > 0, ADC <= 1.5e-3, FreeSurfer label in region (identical exclusion to `slide_table_v2.md`). Medians over voxels.",
        "",
        "## 1. Estimates, old vs new (cells: old / new (old/new))",
        "",
        *lines_sbs,
        "## 2. Residual comparison, A8 MAP (3a)",
        "",
        "RMS per degree of freedom = sqrt(residual_map / 6) (residual_map = SSE over the 9 data columns; 6 dof = 9 - 3 parameters). "
        "'fraction old SSE < new SSE' is over voxels in the region (strictly lower SSE with the old library).",
        "",
        *ra,
        "",
        f"## 3. Clamped-region exposure, A8 (3b): fraction of voxels with v_i > {VI_CLAMP}",
        "",
        "MAP = v_i of the selected library entry; Bayes = posterior mean v_i (`vi_map`).",
        "",
        *rb,
        "",
        "## 4. Edge railing of the old library (3c)",
        "",
        f"Bayes posterior means within {int(EDGE_FRAC * 100)}% of the old grid min / max (cells: low edge / high edge). "
        "Definition A, as a fraction of the grid range (rho: <= 1.1450e5 / >= 2.9550e6; V: <= 0.6405 / >= 8.5495; k_io: <= 5.95 / >= 95.05):",
        "",
        *edges["range_table"],
        "",
        "Definition B, relative to the edge value (rho: <= 1.05e5 / >= 2.85e6; V: <= 0.1995 / >= 8.55; k_io: <= 1.05 / >= 95):",
        "",
        *edges["rel_table"],
        "",
        "A8 MAP picks exactly at an old-grid edge (old-library fit):",
        "",
        *mp,
        "",
        "Context: new-library posterior-mean rho above the old rho max (3e6):",
        "",
        *ctx,
        "",
        "## 5. Sensitivity in the clean region, A8 Bayes (3d)",
        "",
        "Medians of posterior means. The two `vi078` rows restrict both libraries to v_i <= 0.78 (the new-library row also rho <= 3e6); "
        "the unrestricted rows repeat the earlier fits for reference.",
        "",
        *sn,
        "",
    ]
    (OUT / "oldlib_vs_newlib.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "oldlib_vs_newlib.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
