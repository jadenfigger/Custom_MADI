"""Limit checks for models.py -> outputs/validation.md (not overwritten unless --force).

    python analysis/cdmd_cohort/sphere_exchange_comparison/validate_models.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models as M  # noqa: E402
from models import nm  # noqa: E402

OUT = HERE / "outputs" / "validation.md"
DELTA = 8.0
B = np.array([1.5, 2.4, 3.45, 4.75, 6.0, 2.3, 4.25, 6.75, 9.85, 13.5, 17.8])
DL = np.array([19.0] * 5 + [49.0] * 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        print(f"[skip] {OUT} exists")
        return
    L = ["# Forward-model validation (`validate_models.py`)", "",
         "Protocol shells: Δ19 b 1.5–6.0, Δ49 b 2.3–17.8 ms/µm², δ 8 ms, unless stated.", "",
         "| # | check | reference | max abs error / ratio |", "|---|---|---|---|"]

    def row(i, name, ref, val):
        L.append(f"| {i} | {name} | {ref} | {val} |")
        print(i, name, val, flush=True)

    mu = M.MU
    # 1 roots
    row(1, "first sphere roots of j1'(x)=0", "2.081576, 5.940370, 9.205840",
        ", ".join(f"{x:.6f}" for x in mu[:3]))
    # 2 narrow-pulse long-time limit: ln S -> -q^2 R^2 / 5, q = gamma G delta
    R, D = 5.0, 3.0
    dl, DLl = 0.01, 5000.0
    bb = np.array([0.5, 2.0, 8.0]) * 1e-3   # small q R so the Gaussian limit holds exactly
    lnS = np.array([M.gpd_sphere_lnS(x, DLl, dl, R, D, mu) for x in bb])
    qq = np.sqrt(bb / (DLl - dl / 3))   # q in rad/um (gamma G delta with b = q^2 t)
    ref = -(qq ** 2) * R ** 2 / 5
    row(2, "GPD sphere, narrow pulse, Δ→∞: ln S / (−q²R²/5)", "1", f"{np.max(np.abs(lnS / ref - 1)):.2e}")
    # 3 large-sphere free limit: the deviation is the Mitra short-time surface term ~ (S/V) sqrt(D t) ~ 1/R
    for Rb, nr in ((100.0, 200), (400.0, 400)):
        mur = M.sphere_roots(nr)
        lnS = np.array([M.gpd_sphere_lnS(x, y, DELTA, Rb, D, mur) for x, y in zip(B[:4], DL[:4])])
        row(3, f"GPD sphere, R = {Rb:.0f} µm ({nr} roots): ln S / (−bD)", "1 − O((S/V)√(Dt)) → 1 as 1/R",
            f"{np.max(np.abs(lnS / (-B[:4] * D) - 1)):.2e}")
    # 4 long-pulse motional narrowing (Neuman 1974): ln S -> -(16/175) g^2 R^4 delta / D, delta = Delta >> R^2/D
    Rn, dlong = 1.5, 60.0
    bb = np.array([1.0, 5.0, 20.0])
    lnS = np.array([M.gpd_sphere_lnS(x, dlong, dlong, Rn, D, mu) for x in bb])
    g2 = bb / (dlong ** 2 * (dlong - dlong / 3))
    ref = -(16.0 / 175.0) * g2 * Rn ** 4 * dlong / D
    row(4, "GPD sphere, long pulse δ=Δ=60 ms, R 1.5 µm: ln S / Neuman −(16/175)γ²G²R⁴δ/D", "1 − O(R²/Dδ)",
        f"{np.max(np.abs(lnS / ref - 1)):.2e} (R²/(Dδ) = {Rn**2/(D*dlong):.3f})")
    # 5 Monte Carlo vs GPD at protocol, R 3 and 5.5 um
    for Rm in (3.0, 5.5):
        t0 = time.time()
        mc = M.mc_sphere_signal(Rm, 3.0, B, DL, DELTA, 20000, 0.01, 7)
        gp = M.sphere_signal(Rm, 3.0, B, DL, DELTA, mu)
        se = np.sqrt((1 - mc ** 2) / 2 / 20000)
        k = int(np.argmax(np.abs(mc - gp)))
        row(5, f"GPD vs Monte Carlo sphere, D_in 3.0, R {Rm} µm (20k walkers, dt 10 µs)", "MC (SE ≤ "
            f"{se.max():.4f})", f"max |Δ| {np.max(np.abs(mc - gp)):.4f} at b {B[k]}/Δ{DL[k]:.0f} "
            f"(MC {mc[k]:.4f}, GPD {gp[k]:.4f}); {time.time() - t0:.0f} s")
        L.append(f"|  | per shell MC | | {' '.join(f'{x:.4f}' for x in mc)} |")
        L.append(f"|  | per shell GPD | | {' '.join(f'{x:.4f}' for x in gp)} |")
    # 6 sphere+exchange: no exchange
    d, vin, Din, Dex = 11.0, 0.85, 3.0, 0.8
    s = M.sphere_exchange_signal(d, vin, Din, Dex, 0.0, B, DL, DELTA, mu, nm.N_RAMP, False)
    ref = vin * M.sphere_signal(d / 2, Din, B, DL, DELTA, mu) + (1 - vin) * np.exp(-B * Dex)
    row(6, "sphere+exchange, k_io = 0", "v S_sphere + (1−v) e^{−bD_ex}", f"{np.max(np.abs(s - ref)):.1e}")
    # 7 fast exchange
    adc = -np.log(M.sphere_signal(d / 2, Din, B, DL, DELTA, mu)) / B
    ref = np.exp(-B * (vin * adc + (1 - vin) * Dex))
    for kio in (1.0, 1e2, 1e4):
        s = M.sphere_exchange_signal(d, vin, Din, Dex, kio, B, DL, DELTA, mu, nm.N_RAMP, False)
        row(7, f"sphere+exchange, k_io = {kio*1e3:.0e} s⁻¹ (v_in 0.85)", "exp(−b(v ADC_in + (1−v) D_ex))",
            f"{np.max(np.abs(s - ref)):.1e}")
    s = M.sphere_exchange_signal(d, 0.99, Din, Dex, 0.5, B, DL, DELTA, mu, nm.N_RAMP, False)
    row(7, "sphere+exchange, v_in 0.99, k_io 500 s⁻¹ (k_oi 4.95e4 s⁻¹; overflowed in nexi_model._expm2)",
        "finite, in (0, 1]", f"min {s.min():.4f}, max {s.max():.4f}, finite {np.isfinite(s).all()}")
    # 7b stable integrator vs the validated SMEX kernel at moderate rates
    q2s = B / (DL - DELTA / 3)
    e = max(abs(M._karger_pgse(1.3, Dex, 0.07, 0.07 * vin / (1 - vin), vin, q, Dd, DELTA, nm.N_RAMP)
                - nm._stick_signal(1.3, Dex, 0.07, 0.07 * vin / (1 - vin), vin, q, Dd, DELTA, nm.N_RAMP))
            for q, Dd in zip(q2s, DL))
    row(7, "overflow-free integrator vs nexi_model._stick_signal, k_io 70 s⁻¹", "SMEX kernel", f"{e:.1e}")
    # 8 narrow-pulse waveform vs closed form
    for kio in (0.01, 0.05, 0.2):
        s1 = M.sphere_exchange_signal(d, vin, Din, Dex, kio, B, DL, 1e-3, mu, 40, False)
        s2 = M.sphere_exchange_signal(d, vin, Din, Dex, kio, B, DL, 1e-3, mu, 40, True)
        row(8, f"waveform ODE at δ→0 vs closed-form Kärger, k_io {kio*1e3:.0f} s⁻¹", "closed form",
            f"{np.max(np.abs(s1 - s2)):.1e}")
    # 9 waveform vs solve_ivp
    for kio, vv in ((0.02, vin), (0.07, vin), (0.3, 0.95), (0.5, 0.99)):
        s1 = M.sphere_exchange_signal(d, vv, Din, Dex, kio, B, DL, DELTA, mu, nm.N_RAMP, False)
        s2 = M.sphere_exchange_reference(d, vv, Din, Dex, kio, B, DL, DELTA)
        row(9, f"waveform ODE (Magnus, n_ramp ≥ {nm.N_RAMP}) vs solve_ivp, δ 8, k_io {kio*1e3:.0f} s⁻¹, v_in {vv}",
            "DOP853 rtol 1e-11", f"{np.max(np.abs(s1 - s2)):.1e}")
    # 10 finite vs narrow pulse difference at the protocol (size of the narrow-pulse approximation)
    s1 = M.sphere_exchange_signal(d, vin, Din, Dex, 0.07, B, DL, DELTA, mu, nm.N_RAMP, False)
    s2 = M.sphere_exchange_signal(d, vin, Din, Dex, 0.07, B, DL, DELTA, mu, nm.N_RAMP, True)
    row(10, "finite (δ 8) vs narrow-pulse Kärger at protocol, k_io 70", "(effect size, not an error)",
        f"{np.max(np.abs(s1 - s2)):.1e}")
    # 11 SANDIX: fs = 0 -> SMEX
    P = (60.0, 3.0, 0.8, 0.35)
    s1 = M.sandix_signal(*P, 0.0, 5.0, 3.0, B, DL, DELTA, nm.XI, nm.WXI, mu, nm.N_RAMP)
    s2 = nm.smex_signal(*P, B, DL, DELTA, nm.XI, nm.WXI, nm.N_RAMP)
    row(11, "SANDIX, f_s = 0", "SMEX (nexi_model)", f"{np.max(np.abs(s1 - s2)):.1e}")
    # 12 SANDIX: no exchange -> soma + stick + ball
    s1 = M.sandix_signal(1e9, 3.0, 0.8, 0.35, 0.2, 5.0, 3.0, B, DL, DELTA, nm.XI, nm.WXI, mu, nm.N_RAMP)
    from scipy.special import erf
    stick = np.sqrt(np.pi) / 2 * erf(np.sqrt(B * 3.0)) / np.sqrt(B * 3.0)
    ref = 0.2 * M.sphere_signal(5.0, 3.0, B, DL, DELTA, mu) + 0.8 * (0.35 * stick + 0.65 * np.exp(-B * 0.8))
    row(12, "SANDIX, t_ex → ∞", "f_s S_sphere + (1−f_s)(f·stick + (1−f) e^{−bD_e}), analytic stick",
        f"{np.max(np.abs(s1 - ref)):.1e}")
    L += ["", "Notes: check 2 uses δ 0.01 ms, Δ 5000 ms and qR ≤ 0.007 (Gaussian regime). Check 5 is the size of",
          "the GPD approximation itself at the acquired b-values (not a bug): GPD under-attenuates large spheres",
          "at high q (R 5.5 µm: +0.015 at b 4.75/Δ19, +0.012 at b 9.85/Δ49, +0.033 at b 17.8). The fits use GPD, as Jiang 2022 and",
          "SANDI/SANDIX do. Check 12's 20-point Gauss–Legendre powder average is compared against the closed-form",
          "erf stick. Check 3: the R = 100 → 400 µm deviation falls ~4× (∝ 1/R), the Mitra surface-to-volume term;",
          "for R ≳ 1000 µm the GPD sum loses precision to cancellation (a²Dδ ≪ 1), far outside the fit range d ≤ 30 µm.",
          "Check 7: approach to the fast-exchange limit is O(1/k_io)."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
