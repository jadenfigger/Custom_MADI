# C | frozen protocol v1, before simulations

[Controlling specification](../C_neck_wall.md) incorporated in full, including all six verification blocks. [Machine design](config/design.json) uses Cartesian axes in w,P,D order. No patient data. No scientific claim before complete return.

|Fields|Units and meaning|
|---|---|
|x,y,h,w,center|micrometres, cell coordinates, mesh interval, aperture length and centre height|
|D,P,t|um^2/ms, um/ms, ms|
|q,b,gradient,slew|rad/um, ms/um^2, rad/um/ms, rad/um/ms^2|
|echo, noise, depletion|whole-domain complex mean, additive real SD relative to unity, compartment means|
|a, error|events per intracellular water per second, absolute difference in those units|
|chi2, delta|sum of squared standardized residuals, constrained minus free minimum|

At equilibrium both concentrations are one. Each direction transports 12P per unit depth per ms, divided by populations 96 and 48. Thus a=125P per second and reverse=250P. Net zero. Depletion with return has mixed prediction 2/3 + exp(-3Pt/8)/3 inside. Widening the opening shortens the reflector and leaves membrane area fixed. Equal D, unit density, equal relaxation, external water always present. Reflection symmetry permits even real and odd imaginary half grids for x, and a uniform x profile for y. Zero-gradient padding preserves the mean. Sum the half-cell resistances with 1/P before converting face flux to concentration rate. Exact phase kicks use differences in analytic q. Compare independent spatial and temporal solutions. Refine by halving until limits hold, without extrapolating crack-tip order. Local probes use x A,B and gap 2 at b=3, plus y controls. Interpolation bias at fixed D is a separate diagnostic using withheld width and permeability on identical meshes. Production refinement covers all channels at the four test corners at D=1.25. Test truth uses finer spacing and different time stepping.

Channel order is gaps then A,B, each x1,x3,y1,y3. Compare D (gaps 2 and 32 repeated), AB and AA (two A sets), 12 common observations plus eight independent errors each. Only signed real echoes enter fits. Low b log contrasts use four powers of b sampling points in each set with zero intercept through cubic order, comparing coefficients on halving for truncation sensitivity. No hardware or clinical interpretation.

Seed 614103 with SHA256 of stage, case, draw and replicate keys into SeedSequence. Freeze maximum linear empirical sealed quantile separately per decoder and SD before any test fits. Reuse primary thresholds for shift. Estimate over every cell including zero face with scaled bounded multistarts. Keep all attempts, gradients, equivalent range within 1e-8 chi squared, smallest tied P, residual and bound diagnostics. Never drop censored or ambiguous cases. Failure costs 10 and adverse classification. Calibration failures block release.

For each panel average absolute error within case then equally over 20. Resample whole arm tuples within case 5000 times, percentile limits 1.25 and 98.75 percent on one minus AB/comparator. Undefined ratios inconclusive. AB Wilson tails 0.05/24 separately for four zero cases and eight P>=0.03. Support needs both lower gains above 10% and zero respectively, all false upper bounds <=5%, all sensitivity lower bounds >=80%. Contradiction if any interval wholly fails, else inconclusive. Withhold support for >1% primary failures in any arm, dense sign reversal or numerically unstable gains. Repeat with identical noise under signed numerical shifts and observed refinement differences. Report shift separately. Fixed cases give no population interval. No additional exclusions or adaptive comparator changes.
