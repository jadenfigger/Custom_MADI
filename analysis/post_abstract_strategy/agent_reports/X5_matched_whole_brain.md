# X5: matched whole-brain CDMD versus Connectome 2.0 window test

Scripts: analysis/post_abstract_strategy/probes/cdmd_maps_prep.py (step 1), analysis/post_abstract_strategy/probes/window_test_matched.py (step 2).
Outputs: work/cdmdmag_sub-002_maps.npz, work/cdmdreal_sub-002_maps.npz, work/window_test_matched.log, work/window_test_matched_fits.csv, work/window_test_matched_signals.csv, work/window_test_matched_ratios.csv, work/window_test_matched_tail_ratios.csv (all under analysis/post_abstract_strategy/).

Numbers are copied verbatim from the log. No interpretation is given here.

Notes on implementation choices:
- CDMD real: the class rule was applied to its own uncorrected signal (the real-valued analogue of the correction), giving 44354 class voxels. The old 379-voxel sample used the magnitude voxel set.
- Shells in the CDMD maps: 16 (Delta 19: 50, 350, 800, 1500, 2400, 3450, 4750, 6000; Delta 49: 200, 950, 2300, 4250, 6750, 9850, 13500, 17800); n_dirs 32 or 64 per shell; 50 b0 volumes.
- A first run crashed at the sanity print (dictionary key 'CDMD real' versus 'CDMD real real'); fixed and rerun in full. The reported log is from the rerun (total 358 s).

## Sanity checks
- Connectome 2.0 reproduces window_test.log: sub-02 class voxels 38772 (log 38772), class median a=1 k_io 70, V 0.402 (log 70, 0.402); sub-03 class voxels 40798 (log 40798), k_io 90, V 0.372 (log 90, 0.372).
- CDMD real class-median signal (b1500 short 0.3228, b4750 short 0.0788, b9850 long 0.0312) is close to the BRIEF3 whole-brain reference values (~0.31-0.32, ~0.079, ~0.031).
- CDMD magnitude whole-brain class-median fit: k_io 75, V 0.754 (a=1, 2nd-moment), not the k_io 45 of the old 379-voxel sample. The class composition therefore changes the CDMD fit.

## Verbatim log sections
### (a) mask and class voxel counts, median sigma
  dataset  mask_voxels  class_voxels    rule_on  median_sigma_class  n_NaN_sigma_mask  cortex_tail  striatum_tail  class n (none)  class n (2nd-moment)  class n (rice-mean)  class n (real)
 CDMD mag       104413         36743 2nd-moment             0.02394                 0        22317          14426         43066.0               36743.0              39665.0             NaN
CDMD real       104115         44354       real             0.02497                 0        26322          18032             NaN                   NaN                  NaN         44354.0
C2 sub-02       117622         38772 2nd-moment             0.02350                 0        13797          24975         42523.0               38772.0              43638.0             NaN
C2 sub-03       116004         40798 2nd-moment             0.02136                 0        15993          24805         43704.0               40798.0              44840.0             NaN

### (b) class-median nine-shell signals (rows: shell; columns: dataset, correction, tail)
                                               b1500 short  b2400 short  b3450 short  b4750 short  b6000 short  b2300 long  b4250 long  b6750 long  b9850 long
CDMD mag mag none                                   0.3257       0.1989       0.1266       0.0838       0.0635      0.2023      0.0870      0.0520      0.0423
CDMD mag mag 2nd-moment                             0.3256       0.1980       0.1234       0.0773       0.0541      0.2013      0.0808      0.0393      0.0250
CDMD mag mag rice-mean                              0.3244       0.1967       0.1229       0.0778       0.0552      0.2000      0.0811      0.0409      0.0273
CDMD mag mag 2nd-moment [cortex-like tail]          0.3116       0.1830       0.1089       0.0636       0.0412      0.1860      0.0664      0.0256      0.0110
CDMD mag mag 2nd-moment [striatum-like tail]        0.3476       0.2203       0.1456       0.0994       0.0755      0.2245      0.1053      0.0625      0.0458
CDMD real real                                      0.3228       0.1963       0.1232       0.0788       0.0567      0.1996      0.0817      0.0428      0.0312
CDMD real real [cortex-like tail]                   0.3073       0.1801       0.1079       0.0652       0.0453      0.1828      0.0676      0.0324      0.0233
CDMD real real [striatum-like tail]                 0.3462       0.2190       0.1450       0.0992       0.0760      0.2233      0.1043      0.0631      0.0473
C2 sub-02 mag none                                  0.3146       0.2001       0.1322       0.0922       0.0734      0.2021      0.0919      0.0563      0.0458
C2 sub-02 mag 2nd-moment                            0.3177       0.2025       0.1336       0.0922       0.0717      0.2033      0.0909      0.0517      0.0382
C2 sub-02 mag rice-mean                             0.3133       0.1980       0.1289       0.0874       0.0671      0.2000      0.0869      0.0474      0.0345
C2 sub-02 mag 2nd-moment [cortex-like tail]         0.2880       0.1788       0.1135       0.0741       0.0551      0.1788      0.0735      0.0349      0.0224
C2 sub-02 mag 2nd-moment [striatum-like tail]       0.3307       0.2128       0.1425       0.1001       0.0793      0.2144      0.1006      0.0606      0.0462
C2 sub-03 mag none                                  0.3180       0.2008       0.1312       0.0900       0.0704      0.2015      0.0894      0.0531      0.0423
C2 sub-03 mag 2nd-moment                            0.3212       0.2035       0.1328       0.0901       0.0693      0.2034      0.0889      0.0495      0.0360
C2 sub-03 mag rice-mean                             0.3170       0.1992       0.1284       0.0858       0.0649      0.1997      0.0849      0.0452      0.0323
C2 sub-03 mag 2nd-moment [cortex-like tail]         0.2914       0.1795       0.1138       0.0738       0.0541      0.1800      0.0715      0.0344      0.0218
C2 sub-03 mag 2nd-moment [striatum-like tail]       0.3362       0.2155       0.1433       0.0993       0.0780      0.2163      0.1000      0.0593      0.0447

### (c) fits per level and mode

--- class median, a=1 ---
                           set           data     n   kio   rho     V    vi  amp  chi2
        CDMD mag (rule voxels)       mag none 36743  45.0 1.001 0.815 0.816  1.0 1.937
        CDMD mag (rule voxels) mag 2nd-moment 36743  75.0 1.246 0.754 0.939  1.0 0.384
        CDMD mag (rule voxels)  mag rice-mean 36743  75.0 1.246 0.754 0.939  1.0 0.522
   CDMD mag [cortex-like tail] mag 2nd-moment 22317  90.0 1.179 0.815 0.961  1.0 2.123
 CDMD mag [striatum-like tail] mag 2nd-moment 14426  45.0 1.116 0.754 0.841  1.0 1.026
       CDMD real (rule voxels)           real 44354  75.0 1.246 0.754 0.939  1.0 1.076
  CDMD real [cortex-like tail]           real 26322  90.0 1.179 0.815 0.961  1.0 0.701
CDMD real [striatum-like tail]           real 18032  40.0 1.057 0.754 0.797  1.0 1.338
       C2 sub-02 (rule voxels)       mag none 38772  70.0 1.931 0.402 0.776  1.0 1.695
       C2 sub-02 (rule voxels) mag 2nd-moment 38772  70.0 1.931 0.402 0.776  1.0 0.846
       C2 sub-02 (rule voxels)  mag rice-mean 38772  80.0 2.040 0.402 0.820  1.0 0.422
  C2 sub-02 [cortex-like tail] mag 2nd-moment 13797  80.0 1.730 0.471 0.814  1.0 0.931
C2 sub-02 [striatum-like tail] mag 2nd-moment 24975  65.0 2.040 0.372 0.758  1.0 1.077
       C2 sub-03 (rule voxels)       mag none 40798  70.0 1.931 0.402 0.776  1.0 0.996
       C2 sub-03 (rule voxels) mag 2nd-moment 40798  90.0 2.276 0.372 0.846  1.0 0.853
       C2 sub-03 (rule voxels)  mag rice-mean 40798  80.0 2.040 0.402 0.820  1.0 0.399
  C2 sub-03 [cortex-like tail] mag 2nd-moment 15993 105.0 2.040 0.435 0.887  1.0 0.518
C2 sub-03 [striatum-like tail] mag 2nd-moment 24805  70.0 2.040 0.402 0.820  1.0 0.770

--- class median, a free ---
                           set           data     n   kio   rho     V    vi   amp  chi2
        CDMD mag (rule voxels)       mag none 36743  45.0 0.947 0.815 0.772 1.086 1.317
        CDMD mag (rule voxels) mag 2nd-moment 36743  60.0 1.000 0.882 0.882 1.096 0.178
        CDMD mag (rule voxels)  mag rice-mean 36743  55.0 0.947 0.882 0.835 1.133 0.132
   CDMD mag [cortex-like tail] mag 2nd-moment 22317 100.0 1.179 0.815 0.961 1.102 1.011
 CDMD mag [striatum-like tail] mag 2nd-moment 14426  40.0 1.000 0.754 0.754 1.097 0.598
       CDMD real (rule voxels)           real 44354  50.0 0.896 0.882 0.791 1.156 0.335
  CDMD real [cortex-like tail]           real 26322  60.0 0.896 0.955 0.855 1.123 0.283
CDMD real [striatum-like tail]           real 18032  40.0 1.000 0.754 0.754 1.093 0.812
       C2 sub-02 (rule voxels)       mag none 38772  65.0 1.931 0.402 0.776 0.960 1.270
       C2 sub-02 (rule voxels) mag 2nd-moment 38772  80.0 2.276 0.372 0.846 0.921 0.369
       C2 sub-02 (rule voxels)  mag rice-mean 38772  85.0 2.154 0.402 0.866 0.942 0.227
  C2 sub-02 [cortex-like tail] mag 2nd-moment 13797 125.0 2.540 0.372 0.944 0.856 0.093
C2 sub-02 [striatum-like tail] mag 2nd-moment 24975  70.0 2.155 0.372 0.801 0.977 0.803
       C2 sub-03 (rule voxels)       mag none 40798  70.0 1.931 0.402 0.776 1.008 0.864
       C2 sub-03 (rule voxels) mag 2nd-moment 40798  85.0 2.154 0.402 0.866 0.966 0.335
       C2 sub-03 (rule voxels)  mag rice-mean 40798  90.0 2.154 0.402 0.866 0.984 0.163
  C2 sub-03 [cortex-like tail] mag 2nd-moment 15993 110.0 2.276 0.402 0.915 0.915 0.046
C2 sub-03 [striatum-like tail] mag 2nd-moment 24805  70.0 2.040 0.402 0.820 0.993 0.672

--- voxel MAP median, a=1 ---
                           set           data    n   kio   rho     V    vi  amp  chi2
        CDMD mag (rule voxels)       mag none 1500  50.0 1.057 0.754 0.835  1.0 4.263
        CDMD mag (rule voxels) mag 2nd-moment 1500  80.0 1.179 0.697 0.939  1.0 4.732
        CDMD mag (rule voxels)  mag rice-mean 1500  75.0 1.179 0.697 0.937  1.0 4.305
   CDMD mag [cortex-like tail] mag 2nd-moment 1500 100.0 1.179 0.754 0.960  1.0 5.329
 CDMD mag [striatum-like tail] mag 2nd-moment 1500  45.0 1.117 0.697 0.822  1.0 4.272
       CDMD real (rule voxels)           real 1500  65.0 1.116 0.754 0.917  1.0 3.215
  CDMD real [cortex-like tail]           real 1500  80.0 1.116 0.815 0.953  1.0 2.465
CDMD real [striatum-like tail]           real 1500  40.0 1.116 0.697 0.816  1.0 3.809
       C2 sub-02 (rule voxels)       mag none 1500  65.0 1.828 0.402 0.752  1.0 3.541
       C2 sub-02 (rule voxels) mag 2nd-moment 1500  75.0 2.039 0.372 0.795  1.0 3.994
       C2 sub-02 (rule voxels)  mag rice-mean 1500  80.0 1.931 0.402 0.820  1.0 3.622
  C2 sub-02 [cortex-like tail] mag 2nd-moment 1500  95.0 1.828 0.435 0.840  1.0 4.861
C2 sub-02 [striatum-like tail] mag 2nd-moment 1500  65.0 2.040 0.372 0.758  1.0 3.829
       C2 sub-03 (rule voxels)       mag none 1500  70.0 1.931 0.402 0.776  1.0 3.306
       C2 sub-03 (rule voxels) mag 2nd-moment 1500  80.0 2.040 0.372 0.813  1.0 3.557
       C2 sub-03 (rule voxels)  mag rice-mean 1500  85.0 2.040 0.402 0.834  1.0 3.199
  C2 sub-03 [cortex-like tail] mag 2nd-moment 1500 100.0 1.931 0.435 0.849  1.0 4.038
C2 sub-03 [striatum-like tail] mag 2nd-moment 1500  70.0 2.154 0.372 0.801  1.0 3.525

--- voxel MAP median, a free ---
                           set           data    n   kio   rho     V    vi   amp  chi2
        CDMD mag (rule voxels)       mag none 1500  45.0 0.896 0.816 0.767 1.170 2.176
        CDMD mag (rule voxels) mag 2nd-moment 1500  65.0 1.001 0.815 0.895 1.152 2.442
        CDMD mag (rule voxels)  mag rice-mean 1500  60.0 1.001 0.815 0.876 1.148 2.148
   CDMD mag [cortex-like tail] mag 2nd-moment 1500  95.0 1.001 0.882 0.955 1.167 2.936
 CDMD mag [striatum-like tail] mag 2nd-moment 1500  40.0 1.057 0.754 0.783 1.104 2.167
       CDMD real (rule voxels)           real 1500  55.0 1.000 0.816 0.841 1.139 1.377
  CDMD real [cortex-like tail]           real 1500  65.0 0.947 0.954 0.889 1.141 1.055
CDMD real [striatum-like tail]           real 1500  40.0 1.001 0.754 0.772 1.136 1.876
       C2 sub-02 (rule voxels)       mag none 1500  65.0 1.828 0.402 0.758 1.027 2.540
       C2 sub-02 (rule voxels) mag 2nd-moment 1500  75.0 2.040 0.372 0.812 1.024 2.841
       C2 sub-02 (rule voxels)  mag rice-mean 1500  80.0 2.040 0.402 0.826 1.007 2.395
  C2 sub-02 [cortex-like tail] mag 2nd-moment 1500 105.0 1.931 0.435 0.879 1.019 3.615
C2 sub-02 [striatum-like tail] mag 2nd-moment 1500  65.0 2.040 0.372 0.771 1.032 2.828
       C2 sub-03 (rule voxels)       mag none 1500  70.0 1.828 0.402 0.764 1.065 2.211
       C2 sub-03 (rule voxels) mag 2nd-moment 1500  80.0 2.040 0.402 0.820 1.049 2.388
       C2 sub-03 (rule voxels)  mag rice-mean 1500  85.0 2.040 0.402 0.840 1.032 2.089
  C2 sub-03 [cortex-like tail] mag 2nd-moment 1500 105.0 1.985 0.435 0.866 1.035 2.800
C2 sub-03 [striatum-like tail] mag 2nd-moment 1500  70.0 2.040 0.372 0.795 1.049 2.333

--- voxel posterior-mean median, a=1 ---
                           set           data    n    kio   rho     V    vi  amp  chi2
        CDMD mag (rule voxels)       mag none 1500 57.112 1.091 0.748 0.849  NaN   NaN
        CDMD mag (rule voxels) mag 2nd-moment 1500 77.491 1.221 0.711 0.912  NaN   NaN
        CDMD mag (rule voxels)  mag rice-mean 1500 75.747 1.197 0.721 0.907  NaN   NaN
   CDMD mag [cortex-like tail] mag 2nd-moment 1500 90.511 1.289 0.741 0.925  NaN   NaN
 CDMD mag [striatum-like tail] mag 2nd-moment 1500 46.815 1.168 0.683 0.831  NaN   NaN
       CDMD real (rule voxels)           real 1500 71.472 1.150 0.738 0.897  NaN   NaN
  CDMD real [cortex-like tail]           real 1500 79.143 1.133 0.805 0.910  NaN   NaN
CDMD real [striatum-like tail]           real 1500 45.736 1.149 0.681 0.821  NaN   NaN
       C2 sub-02 (rule voxels)       mag none 1500 69.699 1.912 0.392 0.767  NaN   NaN
       C2 sub-02 (rule voxels) mag 2nd-moment 1500 78.165 2.028 0.382 0.801  NaN   NaN
       C2 sub-02 (rule voxels)  mag rice-mean 1500 83.550 2.008 0.397 0.821  NaN   NaN
  C2 sub-02 [cortex-like tail] mag 2nd-moment 1500 95.442 1.924 0.421 0.835  NaN   NaN
C2 sub-02 [striatum-like tail] mag 2nd-moment 1500 67.274 2.062 0.367 0.775  NaN   NaN
       C2 sub-03 (rule voxels)       mag none 1500 76.884 2.009 0.393 0.787  NaN   NaN
       C2 sub-03 (rule voxels) mag 2nd-moment 1500 83.705 2.097 0.385 0.816  NaN   NaN
       C2 sub-03 (rule voxels)  mag rice-mean 1500 89.634 2.078 0.396 0.832  NaN   NaN
  C2 sub-03 [cortex-like tail] mag 2nd-moment 1500 98.768 2.005 0.420 0.839  NaN   NaN
C2 sub-03 [striatum-like tail] mag 2nd-moment 1500 75.301 2.184 0.367 0.808  NaN   NaN

--- voxel posterior-mean median, a free ---
                           set           data    n    kio   rho     V    vi  amp  chi2
        CDMD mag (rule voxels)       mag none 1500 53.182 1.019 0.793 0.809  NaN   NaN
        CDMD mag (rule voxels) mag 2nd-moment 1500 71.239 1.115 0.778 0.886  NaN   NaN
        CDMD mag (rule voxels)  mag rice-mean 1500 69.142 1.098 0.785 0.879  NaN   NaN
   CDMD mag [cortex-like tail] mag 2nd-moment 1500 84.342 1.111 0.836 0.907  NaN   NaN
 CDMD mag [striatum-like tail] mag 2nd-moment 1500 46.094 1.127 0.709 0.803  NaN   NaN
       CDMD real (rule voxels)           real 1500 65.560 1.058 0.801 0.861  NaN   NaN
  CDMD real [cortex-like tail]           real 1500 74.119 1.028 0.870 0.879  NaN   NaN
CDMD real [striatum-like tail]           real 1500 44.406 1.099 0.712 0.789  NaN   NaN
       C2 sub-02 (rule voxels)       mag none 1500 70.547 1.934 0.392 0.757  NaN   NaN
       C2 sub-02 (rule voxels) mag 2nd-moment 1500 79.449 2.032 0.385 0.797  NaN   NaN
       C2 sub-02 (rule voxels)  mag rice-mean 1500 83.501 2.010 0.400 0.812  NaN   NaN
  C2 sub-02 [cortex-like tail] mag 2nd-moment 1500 94.677 1.901 0.429 0.824  NaN   NaN
C2 sub-02 [striatum-like tail] mag 2nd-moment 1500 69.001 2.078 0.368 0.767  NaN   NaN
       C2 sub-03 (rule voxels)       mag none 1500 75.998 1.973 0.398 0.769  NaN   NaN
       C2 sub-03 (rule voxels) mag 2nd-moment 1500 83.633 2.041 0.392 0.801  NaN   NaN
       C2 sub-03 (rule voxels)  mag rice-mean 1500 88.342 2.028 0.405 0.815  NaN   NaN
  C2 sub-03 [cortex-like tail] mag 2nd-moment 1500 97.564 1.918 0.434 0.822  NaN   NaN
C2 sub-03 [striatum-like tail] mag 2nd-moment 1500 74.722 2.136 0.372 0.792  NaN   NaN

### (d) ratios C2/CDMD: V, k_io, rho, v_i (CDMD mag with the same correction; and CDMD real)
(d1) versus CDMD magnitude with the same correction
   sub   versus correction                       level   mode  n_C2  n_CDMD  V_C2  V_CDMD  V_ratio  kio_C2  kio_CDMD  k_ratio  rho_C2  rho_CDMD  rho_ratio  vi_C2  vi_CDMD  vi_ratio
sub-02 CDMD mag 2nd-moment                class median    a=1 38772   36743 0.402   0.754    0.533  70.000    75.000    0.933   1.931     1.246      1.550  0.776    0.939     0.827
sub-02 CDMD mag 2nd-moment                class median a free 38772   36743 0.372   0.882    0.421  80.000    60.000    1.333   2.276     1.000      2.276  0.846    0.882     0.959
sub-02 CDMD mag 2nd-moment            voxel MAP median    a=1  1500    1500 0.372   0.697    0.534  75.000    80.000    0.938   2.039     1.179      1.729  0.795    0.939     0.847
sub-02 CDMD mag 2nd-moment            voxel MAP median a free  1500    1500 0.372   0.815    0.456  75.000    65.000    1.154   2.040     1.001      2.039  0.812    0.895     0.908
sub-02 CDMD mag 2nd-moment voxel posterior-mean median    a=1  1500    1500 0.382   0.711    0.538  78.165    77.491    1.009   2.028     1.221      1.661  0.801    0.912     0.878
sub-02 CDMD mag 2nd-moment voxel posterior-mean median a free  1500    1500 0.385   0.778    0.496  79.449    71.239    1.115   2.032     1.115      1.822  0.797    0.886     0.900
sub-02 CDMD mag  rice-mean                class median    a=1 38772   36743 0.402   0.754    0.533  80.000    75.000    1.067   2.040     1.246      1.637  0.820    0.939     0.873
sub-02 CDMD mag  rice-mean                class median a free 38772   36743 0.402   0.882    0.456  85.000    55.000    1.545   2.154     0.947      2.275  0.866    0.835     1.037
sub-02 CDMD mag  rice-mean            voxel MAP median    a=1  1500    1500 0.402   0.697    0.577  80.000    75.000    1.067   1.931     1.179      1.637  0.820    0.937     0.875
sub-02 CDMD mag  rice-mean            voxel MAP median a free  1500    1500 0.402   0.815    0.493  80.000    60.000    1.333   2.040     1.001      2.039  0.826    0.876     0.943
sub-02 CDMD mag  rice-mean voxel posterior-mean median    a=1  1500    1500 0.397   0.721    0.550  83.550    75.747    1.103   2.008     1.197      1.677  0.821    0.907     0.905
sub-02 CDMD mag  rice-mean voxel posterior-mean median a free  1500    1500 0.400   0.785    0.510  83.501    69.142    1.208   2.010     1.098      1.830  0.812    0.879     0.924
sub-02 CDMD mag       none                class median    a=1 38772   36743 0.402   0.815    0.493  70.000    45.000    1.556   1.931     1.001      1.930  0.776    0.816     0.952
sub-02 CDMD mag       none                class median a free 38772   36743 0.402   0.815    0.493  65.000    45.000    1.444   1.931     0.947      2.039  0.776    0.772     1.005
sub-02 CDMD mag       none            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  65.000    50.000    1.300   1.828     1.057      1.729  0.752    0.835     0.901
sub-02 CDMD mag       none            voxel MAP median a free  1500    1500 0.402   0.816    0.493  65.000    45.000    1.444   1.828     0.896      2.039  0.758    0.767     0.989
sub-02 CDMD mag       none voxel posterior-mean median    a=1  1500    1500 0.392   0.748    0.524  69.699    57.112    1.220   1.912     1.091      1.752  0.767    0.849     0.904
sub-02 CDMD mag       none voxel posterior-mean median a free  1500    1500 0.392   0.793    0.495  70.547    53.182    1.327   1.934     1.019      1.898  0.757    0.809     0.936
sub-03 CDMD mag 2nd-moment                class median    a=1 40798   36743 0.372   0.754    0.493  90.000    75.000    1.200   2.276     1.246      1.827  0.846    0.939     0.901
sub-03 CDMD mag 2nd-moment                class median a free 40798   36743 0.402   0.882    0.456  85.000    60.000    1.417   2.154     1.000      2.154  0.866    0.882     0.982
sub-03 CDMD mag 2nd-moment            voxel MAP median    a=1  1500    1500 0.372   0.697    0.534  80.000    80.000    1.000   2.040     1.179      1.730  0.813    0.939     0.866
sub-03 CDMD mag 2nd-moment            voxel MAP median a free  1500    1500 0.402   0.815    0.493  80.000    65.000    1.231   2.040     1.001      2.039  0.820    0.895     0.916
sub-03 CDMD mag 2nd-moment voxel posterior-mean median    a=1  1500    1500 0.385   0.711    0.542  83.705    77.491    1.080   2.097     1.221      1.718  0.816    0.912     0.895
sub-03 CDMD mag 2nd-moment voxel posterior-mean median a free  1500    1500 0.392   0.778    0.504  83.633    71.239    1.174   2.041     1.115      1.830  0.801    0.886     0.903
sub-03 CDMD mag  rice-mean                class median    a=1 40798   36743 0.402   0.754    0.533  80.000    75.000    1.067   2.040     1.246      1.637  0.820    0.939     0.873
sub-03 CDMD mag  rice-mean                class median a free 40798   36743 0.402   0.882    0.456  90.000    55.000    1.636   2.154     0.947      2.275  0.866    0.835     1.037
sub-03 CDMD mag  rice-mean            voxel MAP median    a=1  1500    1500 0.402   0.697    0.577  85.000    75.000    1.133   2.040     1.179      1.730  0.834    0.937     0.889
sub-03 CDMD mag  rice-mean            voxel MAP median a free  1500    1500 0.402   0.815    0.493  85.000    60.000    1.417   2.040     1.001      2.039  0.840    0.876     0.959
sub-03 CDMD mag  rice-mean voxel posterior-mean median    a=1  1500    1500 0.396   0.721    0.550  89.634    75.747    1.183   2.078     1.197      1.736  0.832    0.907     0.917
sub-03 CDMD mag  rice-mean voxel posterior-mean median a free  1500    1500 0.405   0.785    0.516  88.342    69.142    1.278   2.028     1.098      1.846  0.815    0.879     0.928
sub-03 CDMD mag       none                class median    a=1 40798   36743 0.402   0.815    0.493  70.000    45.000    1.556   1.931     1.001      1.930  0.776    0.816     0.952
sub-03 CDMD mag       none                class median a free 40798   36743 0.402   0.815    0.493  70.000    45.000    1.556   1.931     0.947      2.039  0.776    0.772     1.005
sub-03 CDMD mag       none            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  70.000    50.000    1.400   1.931     1.057      1.827  0.776    0.835     0.929
sub-03 CDMD mag       none            voxel MAP median a free  1500    1500 0.402   0.816    0.493  70.000    45.000    1.556   1.828     0.896      2.039  0.764    0.767     0.996
sub-03 CDMD mag       none voxel posterior-mean median    a=1  1500    1500 0.393   0.748    0.525  76.884    57.112    1.346   2.009     1.091      1.841  0.787    0.849     0.926
sub-03 CDMD mag       none voxel posterior-mean median a free  1500    1500 0.398   0.793    0.502  75.998    53.182    1.429   1.973     1.019      1.936  0.769    0.809     0.950
(d2) versus CDMD real-valued (uncorrected)
   sub    versus    correction                       level   mode  n_C2  n_CDMD  V_C2  V_CDMD  V_ratio  kio_C2  kio_CDMD  k_ratio  rho_C2  rho_CDMD  rho_ratio  vi_C2  vi_CDMD  vi_ratio
sub-02 CDMD real C2 2nd-moment                class median    a=1 38772   44354 0.402   0.754    0.533  70.000    75.000    0.933   1.931     1.246      1.550  0.776    0.939     0.827
sub-02 CDMD real C2 2nd-moment                class median a free 38772   44354 0.372   0.882    0.421  80.000    50.000    1.600   2.276     0.896      2.539  0.846    0.791     1.070
sub-02 CDMD real C2 2nd-moment            voxel MAP median    a=1  1500    1500 0.372   0.754    0.493  75.000    65.000    1.154   2.039     1.116      1.827  0.795    0.917     0.867
sub-02 CDMD real C2 2nd-moment            voxel MAP median a free  1500    1500 0.372   0.816    0.456  75.000    55.000    1.364   2.040     1.000      2.039  0.812    0.841     0.966
sub-02 CDMD real C2 2nd-moment voxel posterior-mean median    a=1  1500    1500 0.382   0.738    0.518  78.165    71.472    1.094   2.028     1.150      1.764  0.801    0.897     0.893
sub-02 CDMD real C2 2nd-moment voxel posterior-mean median a free  1500    1500 0.385   0.801    0.481  79.449    65.560    1.212   2.032     1.058      1.920  0.797    0.861     0.926
sub-02 CDMD real  C2 rice-mean                class median    a=1 38772   44354 0.402   0.754    0.533  80.000    75.000    1.067   2.040     1.246      1.637  0.820    0.939     0.873
sub-02 CDMD real  C2 rice-mean                class median a free 38772   44354 0.402   0.882    0.456  85.000    50.000    1.700   2.154     0.896      2.403  0.866    0.791     1.095
sub-02 CDMD real  C2 rice-mean            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  80.000    65.000    1.231   1.931     1.116      1.730  0.820    0.917     0.894
sub-02 CDMD real  C2 rice-mean            voxel MAP median a free  1500    1500 0.402   0.816    0.493  80.000    55.000    1.455   2.040     1.000      2.039  0.826    0.841     0.982
sub-02 CDMD real  C2 rice-mean voxel posterior-mean median    a=1  1500    1500 0.397   0.738    0.538  83.550    71.472    1.169   2.008     1.150      1.746  0.821    0.897     0.915
sub-02 CDMD real  C2 rice-mean voxel posterior-mean median a free  1500    1500 0.400   0.801    0.499  83.501    65.560    1.274   2.010     1.058      1.899  0.812    0.861     0.943
sub-02 CDMD real       C2 none                class median    a=1 38772   44354 0.402   0.754    0.533  70.000    75.000    0.933   1.931     1.246      1.550  0.776    0.939     0.827
sub-02 CDMD real       C2 none                class median a free 38772   44354 0.402   0.882    0.456  65.000    50.000    1.300   1.931     0.896      2.154  0.776    0.791     0.982
sub-02 CDMD real       C2 none            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  65.000    65.000    1.000   1.828     1.116      1.637  0.752    0.917     0.821
sub-02 CDMD real       C2 none            voxel MAP median a free  1500    1500 0.402   0.816    0.493  65.000    55.000    1.182   1.828     1.000      1.827  0.758    0.841     0.901
sub-02 CDMD real       C2 none voxel posterior-mean median    a=1  1500    1500 0.392   0.738    0.532  69.699    71.472    0.975   1.912     1.150      1.663  0.767    0.897     0.856
sub-02 CDMD real       C2 none voxel posterior-mean median a free  1500    1500 0.392   0.801    0.490  70.547    65.560    1.076   1.934     1.058      1.828  0.757    0.861     0.880
sub-03 CDMD real C2 2nd-moment                class median    a=1 40798   44354 0.372   0.754    0.493  90.000    75.000    1.200   2.276     1.246      1.827  0.846    0.939     0.901
sub-03 CDMD real C2 2nd-moment                class median a free 40798   44354 0.402   0.882    0.456  85.000    50.000    1.700   2.154     0.896      2.403  0.866    0.791     1.095
sub-03 CDMD real C2 2nd-moment            voxel MAP median    a=1  1500    1500 0.372   0.754    0.493  80.000    65.000    1.231   2.040     1.116      1.827  0.813    0.917     0.887
sub-03 CDMD real C2 2nd-moment            voxel MAP median a free  1500    1500 0.402   0.816    0.493  80.000    55.000    1.455   2.040     1.000      2.039  0.820    0.841     0.975
sub-03 CDMD real C2 2nd-moment voxel posterior-mean median    a=1  1500    1500 0.385   0.738    0.523  83.705    71.472    1.171   2.097     1.150      1.824  0.816    0.897     0.910
sub-03 CDMD real C2 2nd-moment voxel posterior-mean median a free  1500    1500 0.392   0.801    0.489  83.633    65.560    1.276   2.041     1.058      1.929  0.801    0.861     0.930
sub-03 CDMD real  C2 rice-mean                class median    a=1 40798   44354 0.402   0.754    0.533  80.000    75.000    1.067   2.040     1.246      1.637  0.820    0.939     0.873
sub-03 CDMD real  C2 rice-mean                class median a free 40798   44354 0.402   0.882    0.456  90.000    50.000    1.800   2.154     0.896      2.403  0.866    0.791     1.095
sub-03 CDMD real  C2 rice-mean            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  85.000    65.000    1.308   2.040     1.116      1.827  0.834    0.917     0.909
sub-03 CDMD real  C2 rice-mean            voxel MAP median a free  1500    1500 0.402   0.816    0.493  85.000    55.000    1.545   2.040     1.000      2.039  0.840    0.841     0.998
sub-03 CDMD real  C2 rice-mean voxel posterior-mean median    a=1  1500    1500 0.396   0.738    0.538  89.634    71.472    1.254   2.078     1.150      1.808  0.832    0.897     0.927
sub-03 CDMD real  C2 rice-mean voxel posterior-mean median a free  1500    1500 0.405   0.801    0.505  88.342    65.560    1.348   2.028     1.058      1.916  0.815    0.861     0.947
sub-03 CDMD real       C2 none                class median    a=1 40798   44354 0.402   0.754    0.533  70.000    75.000    0.933   1.931     1.246      1.550  0.776    0.939     0.827
sub-03 CDMD real       C2 none                class median a free 40798   44354 0.402   0.882    0.456  70.000    50.000    1.400   1.931     0.896      2.154  0.776    0.791     0.982
sub-03 CDMD real       C2 none            voxel MAP median    a=1  1500    1500 0.402   0.754    0.533  70.000    65.000    1.077   1.931     1.116      1.730  0.776    0.917     0.847
sub-03 CDMD real       C2 none            voxel MAP median a free  1500    1500 0.402   0.816    0.493  70.000    55.000    1.273   1.828     1.000      1.827  0.764    0.841     0.908
sub-03 CDMD real       C2 none voxel posterior-mean median    a=1  1500    1500 0.393   0.738    0.533  76.884    71.472    1.076   2.009     1.150      1.747  0.787    0.897     0.877
sub-03 CDMD real       C2 none voxel posterior-mean median a free  1500    1500 0.398   0.801    0.496  75.998    65.560    1.159   1.973     1.058      1.865  0.769    0.861     0.893

### (e) ratios C2/CDMD for the two tail bins (magnitude, 2nd-moment correction)
   sub   versus               tail            level   mode  n_C2  n_CDMD  V_C2  V_CDMD  V_ratio  kio_C2  kio_CDMD  k_ratio  rho_C2  rho_CDMD  rho_ratio  vi_C2  vi_CDMD  vi_ratio
sub-02 CDMD mag   cortex-like tail     class median    a=1 13797   22317 0.471   0.815    0.577    80.0      90.0    0.889   1.730     1.179      1.467  0.814    0.961     0.847
sub-02 CDMD mag   cortex-like tail     class median a free 13797   22317 0.372   0.815    0.456   125.0     100.0    1.250   2.540     1.179      2.154  0.944    0.961     0.982
sub-02 CDMD mag   cortex-like tail voxel MAP median    a=1  1500    1500 0.435   0.754    0.577    95.0     100.0    0.950   1.828     1.179      1.550  0.840    0.960     0.875
sub-02 CDMD mag   cortex-like tail voxel MAP median a free  1500    1500 0.435   0.882    0.493   105.0      95.0    1.105   1.931     1.001      1.930  0.879    0.955     0.921
sub-02 CDMD mag striatum-like tail     class median    a=1 24975   14426 0.372   0.754    0.493    65.0      45.0    1.444   2.040     1.116      1.827  0.758    0.841     0.901
sub-02 CDMD mag striatum-like tail     class median a free 24975   14426 0.372   0.754    0.493    70.0      40.0    1.750   2.155     1.000      2.154  0.801    0.754     1.062
sub-02 CDMD mag striatum-like tail voxel MAP median    a=1  1500    1500 0.372   0.697    0.533    65.0      45.0    1.444   2.040     1.117      1.827  0.758    0.822     0.923
sub-02 CDMD mag striatum-like tail voxel MAP median a free  1500    1500 0.372   0.754    0.493    65.0      40.0    1.625   2.040     1.057      1.930  0.771    0.783     0.984
sub-03 CDMD mag   cortex-like tail     class median    a=1 15993   22317 0.435   0.815    0.533   105.0      90.0    1.167   2.040     1.179      1.730  0.887    0.961     0.923
sub-03 CDMD mag   cortex-like tail     class median a free 15993   22317 0.402   0.815    0.493   110.0     100.0    1.100   2.276     1.179      1.930  0.915    0.961     0.952
sub-03 CDMD mag   cortex-like tail voxel MAP median    a=1  1500    1500 0.435   0.754    0.577   100.0     100.0    1.000   1.931     1.179      1.637  0.849    0.960     0.885
sub-03 CDMD mag   cortex-like tail voxel MAP median a free  1500    1500 0.435   0.882    0.493   105.0      95.0    1.105   1.985     1.001      1.984  0.866    0.955     0.908
sub-03 CDMD mag striatum-like tail     class median    a=1 24805   14426 0.402   0.754    0.533    70.0      45.0    1.556   2.040     1.116      1.827  0.820    0.841     0.975
sub-03 CDMD mag striatum-like tail     class median a free 24805   14426 0.402   0.754    0.533    70.0      40.0    1.750   2.040     1.000      2.039  0.820    0.754     1.088
sub-03 CDMD mag striatum-like tail voxel MAP median    a=1  1500    1500 0.372   0.697    0.533    70.0      45.0    1.556   2.154     1.117      1.929  0.801    0.822     0.975
sub-03 CDMD mag striatum-like tail voxel MAP median a free  1500    1500 0.372   0.754    0.493    70.0      40.0    1.750   2.040     1.057      1.930  0.795    0.783     1.015

### sanity: Connectome 2.0 must reproduce work/window_test.log
   C2 sub-02: class voxels 38772 (log 38772); class median a=1 k_io 70.0 (log 70.0), V 0.402 (log 0.402)
   C2 sub-03: class voxels 40798 (log 40798); class median a=1 k_io 90.0 (log 90.0), V 0.372 (log 0.372)
   CDMD real class-median signal: [0.3228, 0.1963, 0.1232, 0.0788, 0.0567, 0.1996, 0.0817, 0.0428, 0.0312]
   reference 'whole-brain' values quoted in BRIEF3: b1500 short ~0.31-0.32, b4750 short ~0.079, b9850 long ~0.031

### (f) CSF check, CDMD maps (voxels in mask with ADC 350-800 > 2.5 and S350 > 0.2)
      map  csf_voxels  median_apparent_diffusivity_um2_per_ms   p90
 CDMD mag        1649                                   2.952 3.357
CDMD real        1546                                   2.982 3.625

total 358s
