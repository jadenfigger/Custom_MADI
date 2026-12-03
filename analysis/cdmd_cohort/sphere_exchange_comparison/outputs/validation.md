# Forward-model validation (`validate_models.py`)

Protocol shells: Δ19 b 1.5–6.0, Δ49 b 2.3–17.8 ms/µm², δ 8 ms, unless stated.

| # | check | reference | max abs error / ratio |
|---|---|---|---|
| 1 | first sphere roots of j1'(x)=0 | 2.081576, 5.940370, 9.205840 | 2.081576, 5.940370, 9.205840 |
| 2 | GPD sphere, narrow pulse, Δ→∞: ln S / (−q²R²/5) | 1 | 1.96e-03 |
| 3 | GPD sphere, R = 100 µm (200 roots): ln S / (−bD) | 1 − O((S/V)√(Dt)) → 1 as 1/R | 6.60e-02 |
| 3 | GPD sphere, R = 400 µm (400 roots): ln S / (−bD) | 1 − O((S/V)√(Dt)) → 1 as 1/R | 1.59e-02 |
| 4 | GPD sphere, long pulse δ=Δ=60 ms, R 1.5 µm: ln S / Neuman −(16/175)γ²G²R⁴δ/D | 1 − O(R²/Dδ) | 4.32e-03 (R²/(Dδ) = 0.013) |
| 5 | GPD vs Monte Carlo sphere, D_in 3.0, R 3.0 µm (20k walkers, dt 10 µs) | MC (SE ≤ 0.0022) | max |Δ| 0.0018 at b 17.8/Δ49 (MC 0.8955, GPD 0.8974); 104 s |
|  | per shell MC | | 0.9747 0.9598 0.9422 0.9215 0.9031 0.9861 0.9747 0.9601 0.9417 0.9206 0.8955 |
|  | per shell GPD | | 0.9744 0.9594 0.9422 0.9213 0.9016 0.9861 0.9745 0.9598 0.9418 0.9211 0.8974 |
| 5 | GPD vs Monte Carlo sphere, D_in 3.0, R 5.5 µm (20k walkers, dt 10 µs) | MC (SE ≤ 0.0047) | max |Δ| 0.0334 at b 17.8/Δ49 (MC 0.3485, GPD 0.3819); 103 s |
|  | per shell MC | | 0.7919 0.6893 0.5749 0.4664 0.3850 0.8817 0.7932 0.6907 0.5749 0.4596 0.3485 |
|  | per shell GPD | | 0.7948 0.6924 0.5896 0.4832 0.3990 0.8830 0.7947 0.6942 0.5871 0.4819 0.3819 |
| 6 | sphere+exchange, k_io = 0 | v S_sphere + (1−v) e^{−bD_ex} | 4.4e-16 |
| 7 | sphere+exchange, k_io = 1e+03 s⁻¹ (v_in 0.85) | exp(−b(v ADC_in + (1−v) D_ex)) | 4.2e-03 |
| 7 | sphere+exchange, k_io = 1e+05 s⁻¹ (v_in 0.85) | exp(−b(v ADC_in + (1−v) D_ex)) | 4.2e-05 |
| 7 | sphere+exchange, k_io = 1e+07 s⁻¹ (v_in 0.85) | exp(−b(v ADC_in + (1−v) D_ex)) | 4.2e-07 |
| 7 | sphere+exchange, v_in 0.99, k_io 500 s⁻¹ (k_oi 4.95e4 s⁻¹; overflowed in nexi_model._expm2) | finite, in (0, 1] | min 0.3347, max 0.8680, finite True |
| 7 | overflow-free integrator vs nexi_model._stick_signal, k_io 70 s⁻¹ | SMEX kernel | 1.4e-07 |
| 8 | waveform ODE at δ→0 vs closed-form Kärger, k_io 10 s⁻¹ | closed form | 9.8e-12 |
| 8 | waveform ODE at δ→0 vs closed-form Kärger, k_io 50 s⁻¹ | closed form | 1.4e-11 |
| 8 | waveform ODE at δ→0 vs closed-form Kärger, k_io 200 s⁻¹ | closed form | 1.5e-11 |
| 9 | waveform ODE (Magnus, n_ramp ≥ 6) vs solve_ivp, δ 8, k_io 20 s⁻¹, v_in 0.85 | DOP853 rtol 1e-11 | 1.3e-06 |
| 9 | waveform ODE (Magnus, n_ramp ≥ 6) vs solve_ivp, δ 8, k_io 70 s⁻¹, v_in 0.85 | DOP853 rtol 1e-11 | 1.2e-07 |
| 9 | waveform ODE (Magnus, n_ramp ≥ 6) vs solve_ivp, δ 8, k_io 300 s⁻¹, v_in 0.95 | DOP853 rtol 1e-11 | 3.0e-11 |
| 9 | waveform ODE (Magnus, n_ramp ≥ 6) vs solve_ivp, δ 8, k_io 500 s⁻¹, v_in 0.99 | DOP853 rtol 1e-11 | 1.0e-10 |
| 10 | finite (δ 8) vs narrow-pulse Kärger at protocol, k_io 70 | (effect size, not an error) | 2.7e-03 |
| 11 | SANDIX, f_s = 0 | SMEX (nexi_model) | 0.0e+00 |
| 12 | SANDIX, t_ex → ∞ | f_s S_sphere + (1−f_s)(f·stick + (1−f) e^{−bD_e}), analytic stick | 1.0e-09 |

Notes: check 2 uses δ 0.01 ms, Δ 5000 ms and qR ≤ 0.007 (Gaussian regime). Check 5 is the size of
the GPD approximation itself at the acquired b-values (not a bug): GPD under-attenuates large spheres
at high q (R 5.5 µm: +0.015 at b 4.75/Δ19, +0.012 at b 9.85/Δ49, +0.033 at b 17.8). The fits use GPD, as Jiang 2022 and
SANDI/SANDIX do. Check 12's 20-point Gauss–Legendre powder average is compared against the closed-form
erf stick. Check 3: the R = 100 → 400 µm deviation falls ~4× (∝ 1/R), the Mitra surface-to-volume term;
for R ≳ 1000 µm the GPD sum loses precision to cancellation (a²Dδ ≪ 1), far outside the fit range d ≤ 30 µm.
Check 7: approach to the fast-exchange limit is O(1/k_io).
