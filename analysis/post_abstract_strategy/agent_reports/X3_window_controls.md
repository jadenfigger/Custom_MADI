# X3 window-tracking controls (12 Nov 2026)

Script: analysis/post_abstract_strategy/probes/window_controls.py (128 lines; imports pas.py and window_test.py, writes only under work/).
Log: analysis/post_abstract_strategy/work/window_controls.log. CSV: analysis/post_abstract_strategy/work/window_controls.csv.
All numbers below are verbatim from the log. No interpretation is given here.

Notes on the run:
- A RuntimeWarning (sqrt of invalid value) is printed by the Connectome 2.0 sigma map; the same warning is in window_test.py, and the class voxel counts (38772, 40798) match window_test.log exactly.
- Factor 1.0 signals reproduce work/window_test_signals.csv to 8e-17.
- Control 1 sanity check FAILED: whole-brain class-median signals are not within 5% of the "CDMD real" column (max deviation 29%, at b9850 long). Both are shown below.

## Verbatim log
C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\post_abstract_strategy\probes\window_controls.py:84: RuntimeWarning: invalid value encountered in sqrt
  sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
=== Control 1. whole-brain CDMD sub-002 class (real-valued shell averages) ===
mask voxels 104115; with positive b0 in both files 104115; class voxels 44354
             whole-brain class median  CDMD real (379-voxel sample)   ratio
b1500 short                    0.3228                        0.3252  0.9926
b2400 short                    0.1963                        0.1982  0.9903
b3450 short                    0.1232                        0.1271  0.9696
b4750 short                    0.0788                        0.0852  0.9247
b6000 short                    0.0567                        0.0636  0.8908
b2300 long                     0.1996                        0.2002  0.9969
b4250 long                     0.0817                        0.0850  0.9613
b6750 long                     0.0428                        0.0505  0.8480
b9850 long                     0.0312                        0.0440  0.7097
max |ratio - 1| = 0.2903; within 5%: False
sample-based reference (work/window_test_fits.csv, CDMD sub-002 (rule voxels), real, class median):
  mode   n  kio    rho      V     vi    amp   chi2
   a=1 379 45.0 1.0005 0.8153 0.8158 1.0000 2.6135
a free 379 45.0 0.9471 0.8154 0.7722 1.0829 1.6556

=== Control 2. class-median signals with the highest-b shells dropped ===

=== Control 3. Connectome 2.0 noise-map factor (2nd-moment correction; class voxels fixed at factor 1.0) ===
sub-02: class voxels (factor 1.0) 38772
   check: factor 1.0 signals vs window_test_signals.csv column 'C2 sub-02 mag 2nd-moment': max abs diff 8.33e-17
sub-03: class voxels (factor 1.0) 40798
   check: factor 1.0 signals vs window_test_signals.csv column 'C2 sub-03 mag 2nd-moment': max abs diff 8.33e-17
class-median nine-shell signals:
             sub-02 x0.7  sub-02 x1.0  sub-02 x1.3  sub-03 x0.7  sub-03 x1.0  sub-03 x1.3
b1500 short       0.3189       0.3177       0.3158       0.3222       0.3212       0.3197
b2400 short       0.2045       0.2025       0.1996       0.2051       0.2035       0.2011
b3450 short       0.1367       0.1336       0.1295       0.1354       0.1328       0.1294
b4750 short       0.0963       0.0922       0.0866       0.0937       0.0901       0.0854
b6000 short       0.0768       0.0717       0.0651       0.0737       0.0693       0.0635
b2300 long        0.2054       0.2033       0.2003       0.2052       0.2034       0.2010
b4250 long        0.0952       0.0909       0.0854       0.0927       0.0889       0.0840
b6750 long        0.0582       0.0517       0.0430       0.0553       0.0495       0.0417
b9850 long        0.0460       0.0382       0.0268       0.0431       0.0360       0.0254

=== all fits (work/window_controls.csv) ===
                                 control                    label   mode  n_shells   kio    rho      V     vi    amp   chi2
                C1 whole-brain CDMD real             class median    a=1         9  75.0 1.2455 0.7539 0.9390 1.0000 1.0761
                C1 whole-brain CDMD real             class median a free         9  50.0 0.8964 0.8822 0.7908 1.1564 0.3347
                             C2 9 shells                CDMD real    a=1         9  45.0 1.0005 0.8153 0.8158 1.0000 2.6135
                             C2 9 shells                CDMD real a free         9  45.0 0.9471 0.8154 0.7722 1.0829 1.6556
                             C2 9 shells      CDMD mag 2nd-moment    a=1         9  45.0 1.0571 0.7536 0.7966 1.0000 1.7108
                             C2 9 shells      CDMD mag 2nd-moment a free         9  40.0 0.8962 0.8156 0.7310 1.1027 1.5901
                             C2 9 shells C2 sub-02 mag 2nd-moment    a=1         9  70.0 1.9311 0.4020 0.7763 1.0000 0.8464
                             C2 9 shells C2 sub-02 mag 2nd-moment a free         9  80.0 2.2762 0.3717 0.8460 0.9209 0.3687
                             C2 9 shells C2 sub-03 mag 2nd-moment    a=1         9  90.0 2.2762 0.3717 0.8460 1.0000 0.8531
                             C2 9 shells C2 sub-03 mag 2nd-moment a free         9  85.0 2.1545 0.4021 0.8663 0.9657 0.3345
             C2 8 shells (no long b9850)                CDMD real    a=1         8  60.0 1.1791 0.7538 0.8889 1.0000 1.2123
             C2 8 shells (no long b9850)                CDMD real a free         8  50.0 1.0005 0.8153 0.8158 1.0649 0.3591
             C2 8 shells (no long b9850)      CDMD mag 2nd-moment    a=1         8  45.0 1.0571 0.7536 0.7966 1.0000 0.7295
             C2 8 shells (no long b9850)      CDMD mag 2nd-moment a free         8  45.0 0.9471 0.8154 0.7722 1.0983 0.5962
             C2 8 shells (no long b9850) C2 sub-02 mag 2nd-moment    a=1         8  70.0 1.9311 0.4020 0.7763 1.0000 0.7754
             C2 8 shells (no long b9850) C2 sub-02 mag 2nd-moment a free         8  80.0 2.2762 0.3717 0.8460 0.9204 0.2181
             C2 8 shells (no long b9850) C2 sub-03 mag 2nd-moment    a=1         8  90.0 2.1545 0.4021 0.8663 1.0000 0.5168
             C2 8 shells (no long b9850) C2 sub-03 mag 2nd-moment a free         8  95.0 2.4042 0.3717 0.8937 0.9350 0.1728
C2 7 shells (no long b9850, short b6000)                CDMD real    a=1         7  60.0 1.1791 0.7538 0.8889 1.0000 1.1788
C2 7 shells (no long b9850, short b6000)                CDMD real a free         7  50.0 1.0005 0.8153 0.8158 1.0637 0.2136
C2 7 shells (no long b9850, short b6000)      CDMD mag 2nd-moment    a=1         7  45.0 1.0571 0.7536 0.7966 1.0000 0.6637
C2 7 shells (no long b9850, short b6000)      CDMD mag 2nd-moment a free         7  45.0 0.9471 0.8154 0.7722 1.0962 0.2033
C2 7 shells (no long b9850, short b6000) C2 sub-02 mag 2nd-moment    a=1         7  70.0 1.9311 0.4020 0.7763 1.0000 0.5322
C2 7 shells (no long b9850, short b6000) C2 sub-02 mag 2nd-moment a free         7  75.0 2.0396 0.4021 0.8201 0.9730 0.0832
C2 7 shells (no long b9850, short b6000) C2 sub-03 mag 2nd-moment    a=1         7  90.0 2.1545 0.4021 0.8663 1.0000 0.3043
C2 7 shells (no long b9850, short b6000) C2 sub-03 mag 2nd-moment a free         7  85.0 2.1545 0.4021 0.8663 0.9641 0.0619
                    C3 sub-02 factor 0.7             class median    a=1         9  60.0 1.8278 0.4020 0.7348 1.0000 1.4544
                    C3 sub-02 factor 0.7             class median a free         9  70.0 2.1547 0.3717 0.8008 0.9397 1.0190
                    C3 sub-02 factor 1.0             class median    a=1         9  70.0 1.9311 0.4020 0.7763 1.0000 0.8464
                    C3 sub-02 factor 1.0             class median a free         9  80.0 2.2762 0.3717 0.8460 0.9209 0.3687
                    C3 sub-02 factor 1.3             class median    a=1         9  80.0 2.0396 0.4021 0.8201 1.0000 0.7135
                    C3 sub-02 factor 1.3             class median a free         9 100.0 2.4042 0.3717 0.8937 0.9501 0.1354
                    C3 sub-03 factor 0.7             class median    a=1         9  75.0 2.0396 0.4021 0.8201 1.0000 1.1476
                    C3 sub-03 factor 0.7             class median a free         9  70.0 1.9311 0.4020 0.7763 1.0288 0.8229
                    C3 sub-03 factor 1.0             class median    a=1         9  90.0 2.2762 0.3717 0.8460 1.0000 0.8531
                    C3 sub-03 factor 1.0             class median a free         9  85.0 2.1545 0.4021 0.8663 0.9657 0.3345
                    C3 sub-03 factor 1.3             class median    a=1         9 105.0 2.4042 0.3717 0.8937 1.0000 0.5217
                    C3 sub-03 factor 1.3             class median a free         9 120.0 2.5398 0.3717 0.9441 0.9301 0.1213

=== Control 2 ratios: C2 mag 2nd-moment / CDMD mag 2nd-moment (class median) ===
                               shells   mode    sub  V_ratio  k_ratio
                             9 shells    a=1 sub-02    0.533    1.556
                             9 shells    a=1 sub-03    0.493    2.000
                             9 shells a free sub-02    0.456    2.000
                             9 shells a free sub-03    0.493    2.125
             8 shells (no long b9850)    a=1 sub-02    0.533    1.556
             8 shells (no long b9850)    a=1 sub-03    0.534    2.000
             8 shells (no long b9850) a free sub-02    0.456    1.778
             8 shells (no long b9850) a free sub-03    0.456    2.111
7 shells (no long b9850, short b6000)    a=1 sub-02    0.533    1.556
7 shells (no long b9850, short b6000)    a=1 sub-03    0.534    2.000
7 shells (no long b9850, short b6000) a free sub-02    0.493    1.667
7 shells (no long b9850, short b6000) a free sub-03    0.493    1.889

=== Control 3 ratios to CDMD mag 2nd-moment (9 shells, class median) ===
   sub  factor   mode  V_ratio  k_ratio
sub-02     0.7    a=1    0.533    1.333
sub-02     0.7 a free    0.456    1.750
sub-02     1.0    a=1    0.533    1.556
sub-02     1.0 a free    0.456    2.000
sub-02     1.3    a=1    0.534    1.778
sub-02     1.3 a free    0.456    2.500
sub-03     0.7    a=1    0.534    1.667
sub-03     0.7 a free    0.493    1.750
sub-03     1.0    a=1    0.493    2.000
sub-03     1.0 a free    0.493    2.125
sub-03     1.3    a=1    0.493    2.333
sub-03     1.3 a free    0.456    3.000
