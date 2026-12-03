# P3: preprocessed-data test, Connectome 2.0 sub-01 (raw and preprocessed), 12 Nov 2026

Scope: two new scripts and their outputs, as specified. No existing file was edited. No verdict is stated here; the numbers are copied from the logs.

## Commands run

Run from the repository root, `PYTHONUTF8=1`, with `PYTHONDONTWRITEBYTECODE=1` so no `__pycache__` was written:

```
PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 python analysis/post_abstract_strategy/probes/c2_sub01_noise_diag.py > analysis/post_abstract_strategy/work/c2_sub01_noise_diag.log 2>&1
PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 python analysis/post_abstract_strategy/probes/window_test_preproc.py > analysis/post_abstract_strategy/work/preproc_test.log 2>&1
```

Both exited with code 0. Script 2 took 505 s. No script was modified after it first ran.

Outputs written:
- `analysis/post_abstract_strategy/probes/c2_sub01_noise_diag.py`
- `analysis/post_abstract_strategy/probes/window_test_preproc.py`
- `analysis/post_abstract_strategy/work/c2_sub01_noise_diag.log`, `work/c2_sub01_noise_diag.json`
- `analysis/post_abstract_strategy/work/preproc_test.log`
- `analysis/post_abstract_strategy/work/preproc_test_fits.csv` (150 rows), `work/preproc_test_signals.csv` (33 columns, including all CDMD columns copied from the old signals CSV), `work/preproc_test_ratios.csv` (level column, all three levels)

## 1. Script 1: c2_sub01_noise_diag.py (verbatim log)

```

==================== C2 sub-01raw: c2raw_sub-01_maps.npz ====================
mask voxels: 98468  (non-finite sigma in mask: 0)
sigmap over mask: median 0.0220389  p10 0.0137074  p90 0.033219
b0sd_rel median over mask: 0.0429338
ratio median(sigmap)/median(b0sd_rel): 0.513322
WARNING: eroded ventricle set has 0 voxels (<30); UN-ERODED FALLBACK csf & deep USED.
voxels: csf 926; csf & deep 6; vent 6  (FALLBACK USED)
CSF diffusivity in vent (um^2/ms):
  (i) short Delta 13, LS slope of ln S over b 50/350/800: median 2.7476  p25 2.6665  p75 2.8141  | voxel-mean signals: 2.7479
  (ii) short Delta 13, two-point -ln(S800/S350)/0.45: median 2.6306  p25 2.5821  p75 2.7377  | voxel-mean signals: 2.6583
  (iii) long Delta 30, -ln(S950/S200)/0.75: median 2.4747  p25 2.4419  p75 2.6361  | voxel-mean signals: 2.5226
Noise floor in vent:
         shell     m (mean)    s (sigma)        m/s  sqrt(msq)/s
     D13 b6000     0.018408     0.021019     0.8758       1.0009
     D30 b6750     0.017621     0.021019     0.8383       0.9723
     D30 b9850     0.017665     0.021019     0.8404       0.9640
    D30 b13500     0.017256     0.021019     0.8210       0.9439
    D30 b17800     0.017677     0.021019     0.8410       0.9714


==================== C2 sub-01pre: c2pre_sub-01_maps.npz ====================
mask voxels: 89792  (non-finite sigma in mask: 0)
sigmap over mask: median 0.0204169  p10 0.0130444  p90 0.0307061
b0sd_rel median over mask: 0.0268425
ratio median(sigmap)/median(b0sd_rel): 0.760619
WARNING: eroded ventricle set has 0 voxels (<30); UN-ERODED FALLBACK csf & deep USED.
voxels: csf 731; csf & deep 1; vent 1  (FALLBACK USED)
CSF diffusivity in vent (um^2/ms):
  (i) short Delta 13, LS slope of ln S over b 50/350/800: median 2.6381  p25 2.6381  p75 2.6381  | voxel-mean signals: 2.6381
  (ii) short Delta 13, two-point -ln(S800/S350)/0.45: median 2.5239  p25 2.5239  p75 2.5239  | voxel-mean signals: 2.5239
  (iii) long Delta 30, -ln(S950/S200)/0.75: median 2.6106  p25 2.6106  p75 2.6106  | voxel-mean signals: 2.6106
Noise floor in vent:
         shell     m (mean)    s (sigma)        m/s  sqrt(msq)/s
     D13 b6000     0.016454     0.018628     0.8833       0.9193
     D30 b6750     0.014511     0.018628     0.7790       0.8299
     D30 b9850     0.014075     0.018628     0.7555       0.8031
    D30 b13500     0.013419     0.018628     0.7203       0.7746
    D30 b17800     0.015077     0.018628     0.8094       0.8636


==================== C2 sub-02: c2_sub-02_maps.npz ====================
mask voxels: 117622  (non-finite sigma in mask: 0)
sigmap over mask: median 0.0251885  p10 0.0167  p90 0.0523444
b0sd_rel median over mask: 0.0563305
ratio median(sigmap)/median(b0sd_rel): 0.447155
WARNING: eroded ventricle set has 0 voxels (<30); UN-ERODED FALLBACK csf & deep USED.
voxels: csf 1003; csf & deep 3; vent 3  (FALLBACK USED)
CSF diffusivity in vent (um^2/ms):
  (i) short Delta 13, LS slope of ln S over b 50/350/800: median 2.6636  p25 2.6268  p75 2.6689  | voxel-mean signals: 2.6426
  (ii) short Delta 13, two-point -ln(S800/S350)/0.45: median 2.5211  p25 2.5206  p75 2.5231  | voxel-mean signals: 2.5221
  (iii) long Delta 30, -ln(S950/S200)/0.75: median 2.7629  p25 2.6124  p75 2.7933  | voxel-mean signals: 2.6679
Noise floor in vent:
         shell     m (mean)    s (sigma)        m/s  sqrt(msq)/s
     D13 b6000     0.023030     0.017618     1.3072       1.5199
     D30 b6750     0.022980     0.017618     1.3044       1.5012
     D30 b9850     0.024606     0.017618     1.3967       1.5806
    D30 b13500     0.022472     0.017618     1.2755       1.4708
    D30 b17800     0.024968     0.017618     1.4172       1.6268


==================== C2 sub-03: c2_sub-03_maps.npz ====================
mask voxels: 116004  (non-finite sigma in mask: 0)
sigmap over mask: median 0.0224535  p10 0.0154052  p90 0.0378334
b0sd_rel median over mask: 0.0522664
ratio median(sigmap)/median(b0sd_rel): 0.429597
WARNING: eroded ventricle set has 0 voxels (<30); UN-ERODED FALLBACK csf & deep USED.
voxels: csf 3227; csf & deep 5; vent 5  (FALLBACK USED)
CSF diffusivity in vent (um^2/ms):
  (i) short Delta 13, LS slope of ln S over b 50/350/800: median 2.6364  p25 2.6225  p75 2.7452  | voxel-mean signals: 2.6558
  (ii) short Delta 13, two-point -ln(S800/S350)/0.45: median 2.5467  p25 2.5321  p75 2.6067  | voxel-mean signals: 2.5919
  (iii) long Delta 30, -ln(S950/S200)/0.75: median 2.3861  p25 2.1731  p75 2.4105  | voxel-mean signals: 2.2395
Noise floor in vent:
         shell     m (mean)    s (sigma)        m/s  sqrt(msq)/s
     D13 b6000     0.024947     0.018630     1.3391       1.5581
     D30 b6750     0.023329     0.018630     1.2522       1.4341
     D30 b9850     0.022589     0.018630     1.2125       1.4003
    D30 b13500     0.022222     0.018630     1.1928       1.3721
    D30 b17800     0.022976     0.018630     1.2332       1.4157


==================== across files ====================
R_sigma (ratio of medians over each own mask): 0.926405
median of voxelwise sigmap_pre/sigmap_raw over intersection of masks (86469 voxels, 0 non-finite excluded): 0.958332
F = mean_{D30 b>=6750} m(pre) / same(raw): 0.014270 / 0.017555 = 0.812893
Floor mean over the four Delta-30 shells (b >= 6750), expressed as m/s:
  C2 sub-01raw: mean m = 0.017555; s (vent mean sigma) = 0.021019; m/s = 0.8352
  C2 sub-01pre: mean m = 0.014270; s (vent mean sigma) = 0.018628; m/s = 0.7660
  C2 sub-01pre with sigma/R_sigma: s/R = 0.020108; m/(s/R) = 0.7097

Per-file ventricle voxel counts and CSF diffusivities:
  C2 sub-01raw: vent 6 (fallback True); D short LS 2.7476; D short 2pt 2.6306; D long 2.4747
  C2 sub-01pre: vent 1 (fallback True); D short LS 2.6381; D short 2pt 2.5239; D long 2.6106
  C2 sub-02: vent 3 (fallback True); D short LS 2.6636; D short 2pt 2.5211; D long 2.7629
  C2 sub-03: vent 5 (fallback True); D short LS 2.6364; D short 2pt 2.5467; D long 2.3861

written C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\post_abstract_strategy\work\c2_sub01_noise_diag.json
```

## 2. Script 2: window_test_preproc.py (verbatim tables from work/preproc_test.log)

Full log: work/preproc_test.log. Other levels of table (d) are in work/preproc_test_ratios.csv and the log (lines 288 to 358).

### 2a. Table (a)
```
##### (a) per label: mask, class voxels, per correction, sigma, tails, csf-like
       label  mask_voxels  class_voxels    rule_on  median_sigma_class  NaN_sigma_mask  cortex_tail  striatum_tail  csf_like  csf_median_ADC  csf_p90  class n (none)  class n (2nd-moment)  class n (rice-mean)
   C2 sub-02       117622         38772 2nd-moment             0.02350               0        13797          24975      1003          2.7990   3.0715           42523                 38772                43638
   C2 sub-03       116004         40798 2nd-moment             0.02136               0        15993          24805      3227          2.8601   3.2233           43704                 40798                44840
C2 sub-01raw        98468         37481 2nd-moment             0.02109               0        17033          20448       926          2.8081   3.2068           39274                 37481                40183
C2 sub-01pre        89792         33381 2nd-moment             0.01962               0        15901          17480       731          2.8061   3.2352           34026                 33381                34891
   P-own class voxels 33381; P-rawsig (rice-mean, raw sigma) rule class voxels 34970; overlap 33295
   sub-01pre mask voxels 89792 (own mask; step-0 mask as in process)
```

### 2b. Table (b), nine class-median signals and per-shell ratios
```
##### (b) class-median nine-shell signals and ratios
             CDMD mag mag 2nd-moment  C2 sub-02 mag 2nd-moment  C2 sub-03 mag 2nd-moment  C2 sub-01raw mag 2nd-moment  C2 sub-01pre mag 2nd-moment  C2 sub-01pre mag rice-mean rawsig  C2 sub-01pre mag none  C2 sub-01raw mag none
b1500 short                   0.3256                    0.3177                    0.3212                       0.3152                       0.3155                             0.3146                 0.3155                 0.3138
b2400 short                   0.1980                    0.2025                    0.2035                       0.2009                       0.2012                             0.2002                 0.2017                 0.2004
b3450 short                   0.1234                    0.1336                    0.1328                       0.1305                       0.1301                             0.1295                 0.1320                 0.1309
b4750 short                   0.0773                    0.0922                    0.0901                       0.0873                       0.0863                             0.0859                 0.0897                 0.0890
b6000 short                   0.0541                    0.0717                    0.0693                       0.0662                       0.0644                             0.0641                 0.0691                 0.0688
b2300 long                    0.2013                    0.2033                    0.2034                       0.1944                       0.1941                             0.1932                 0.1948                 0.1937
b4250 long                    0.0808                    0.0909                    0.0889                       0.0857                       0.0836                             0.0830                 0.0868                 0.0864
b6750 long                    0.0393                    0.0517                    0.0495                       0.0464                       0.0422                             0.0420                 0.0496                 0.0505
b9850 long                    0.0250                    0.0382                    0.0360                       0.0324                       0.0274                             0.0271                 0.0383                 0.0396
per-shell ratios:
             pre(none)/raw(none)  pre(2nd own)/raw(2nd)  pre(rice rawsig)/raw(rice)  raw(2nd)/mean(sub02,sub03 2nd)
b1500 short               1.0054                 1.0007                      1.0055                          0.9869
b2400 short               1.0065                 1.0013                      1.0072                          0.9897
b3450 short               1.0082                 0.9976                      1.0094                          0.9793
b4750 short               1.0077                 0.9879                      1.0097                          0.9584
b6000 short               1.0046                 0.9729                      1.0047                          0.9390
b2300 long                1.0055                 0.9983                      1.0058                          0.9561
b4250 long                1.0048                 0.9745                      1.0045                          0.9535
b6750 long                0.9813                 0.9098                      0.9713                          0.9171
b9850 long                0.9679                 0.8460                      0.9206                          0.8731
```

### 2c. Table (d), PRIMARY TABLE, class median
```
##### (d) PRIMARY TABLE; denominators from window_test_matched_fits.csv (set 'CDMD mag (rule voxels)', data 'mag 2nd-moment')
   CDMD class median a=1: V 0.7539  kio 75.0  entry 58082  n 36743
   CDMD class median a free: V 0.8822  kio 60.0  entry 53646  n 36743

--- (d) level 'class median', a=1 (V_ratio = V / V_CDMD(a=1); k_ratio = kio / kio_CDMD(a=1)) ---
                                          variant     n  kio    rho      V     vi  amp   chi2  V_ratio  k_ratio  le_0.65  ge_0.85
                         C2 sub-02 mag 2nd-moment 38772 70.0 1.9311 0.4020 0.7763  1.0 0.8464   0.5332   0.9333     True    False
                          C2 sub-02 mag rice-mean 38772 80.0 2.0396 0.4021 0.8201  1.0 0.4220   0.5334   1.0667     True    False
                               C2 sub-02 mag none 38772 70.0 1.9311 0.4020 0.7763  1.0 1.6947   0.5332   0.9333     True    False
                         C2 sub-03 mag 2nd-moment 40798 90.0 2.2762 0.3717 0.8460  1.0 0.8531   0.4930   1.2000     True    False
                          C2 sub-03 mag rice-mean 40798 80.0 2.0396 0.4021 0.8201  1.0 0.3990   0.5334   1.0667     True    False
                               C2 sub-03 mag none 40798 70.0 1.9311 0.4020 0.7763  1.0 0.9956   0.5332   0.9333     True    False
                      C2 sub-01raw mag 2nd-moment 37481 80.0 2.0396 0.4021 0.8201  1.0 0.1927   0.5334   1.0667     True    False
                       C2 sub-01raw mag rice-mean 37481 95.0 2.2762 0.3717 0.8460  1.0 0.4111   0.4930   1.2667     True    False
                            C2 sub-01raw mag none 37481 70.0 1.9311 0.4020 0.7763  1.0 0.7990   0.5332   0.9333     True    False
              C2 sub-01pre P-own (mag 2nd-moment) 33381 95.0 2.2762 0.3717 0.8460  1.0 0.7099   0.4930   1.2667     True    False
     C2 sub-01pre P-rawsig (mag rice-mean rawsig) 33381 95.0 2.2762 0.3717 0.8460  1.0 0.4924   0.4930   1.2667     True    False
                   C2 sub-01pre P-none (mag none) 33381 80.0 2.1547 0.3717 0.8008  1.0 0.5216   0.4930   1.0667     True    False
           C2 sub-01pre mag rice-mean (own sigma) 33381 80.0 2.0396 0.4021 0.8201  1.0 0.6136   0.5334   1.0667     True    False
               C2 sub-01pre mag 2nd-moment rawsig 33381 95.0 2.2762 0.3717 0.8460  1.0 0.5845   0.4930   1.2667     True    False
C2 sub-01pre rice-mean rawsig, rawsig rule voxels 34970 80.0 2.0396 0.4021 0.8201  1.0 0.5374   0.5334   1.0667     True    False

--- (d) level 'class median', a free (V_ratio = V / V_CDMD(a free); k_ratio = kio / kio_CDMD(a free)) ---
                                          variant     n   kio    rho      V     vi    amp   chi2  V_ratio  k_ratio  le_0.65  ge_0.85
                         C2 sub-02 mag 2nd-moment 38772  80.0 2.2762 0.3717 0.8460 0.9209 0.3687   0.4213   1.3333     True    False
                          C2 sub-02 mag rice-mean 38772  85.0 2.1545 0.4021 0.8663 0.9421 0.2268   0.4558   1.4167     True    False
                               C2 sub-02 mag none 38772  65.0 1.9311 0.4020 0.7763 0.9600 1.2704   0.4556   1.0833     True    False
                         C2 sub-03 mag 2nd-moment 40798  85.0 2.1545 0.4021 0.8663 0.9657 0.3345   0.4558   1.4167     True    False
                          C2 sub-03 mag rice-mean 40798  90.0 2.1545 0.4021 0.8663 0.9841 0.1631   0.4558   1.5000     True    False
                               C2 sub-03 mag none 40798  70.0 1.9311 0.4020 0.7763 1.0084 0.8639   0.4556   1.1667     True    False
                      C2 sub-01raw mag 2nd-moment 37481  80.0 2.0396 0.4021 0.8201 0.9960 0.1636   0.4558   1.3333     True    False
                       C2 sub-01raw mag rice-mean 37481  90.0 2.2762 0.3717 0.8460 0.9653 0.1799   0.4213   1.5000     True    False
                            C2 sub-01raw mag none 37481  70.0 1.8278 0.4020 0.7348 1.0725 0.6166   0.4557   1.1667     True    False
              C2 sub-01pre P-own (mag 2nd-moment) 33381  90.0 2.2762 0.3717 0.8460 0.9746 0.2292   0.4213   1.5000     True    False
     C2 sub-01pre P-rawsig (mag rice-mean rawsig) 33381  90.0 2.2762 0.3717 0.8460 0.9707 0.2360   0.4213   1.5000     True    False
                   C2 sub-01pre P-none (mag none) 33381  80.0 2.1547 0.3717 0.8008 0.9958 0.4891   0.4213   1.3333     True    False
           C2 sub-01pre mag rice-mean (own sigma) 33381  90.0 2.2762 0.3717 0.8460 0.9727 0.1341   0.4213   1.5000     True    False
               C2 sub-01pre mag 2nd-moment rawsig 33381 100.0 2.4042 0.3717 0.8937 0.9418 0.3140   0.4214   1.6667     True    False
C2 sub-01pre rice-mean rawsig, rawsig rule voxels 34970  90.0 2.2762 0.3717 0.8460 0.9784 0.1531   0.4213   1.5000     True    False
```

### 2d. Table (e), within-subject
```
##### (e) WITHIN-SUBJECT: sub-01pre / sub-01raw
                      level   mode                      pair  V_pre  V_raw  V_pre_over_raw  kio_pre  kio_raw  kio_pre_over_raw
               class median    a=1   P-own vs raw 2nd-moment 0.3717 0.4021          0.9243  95.0000  80.0000            1.1875
               class median    a=1 P-rawsig vs raw rice-mean 0.3717 0.3717          1.0000  95.0000  95.0000            1.0000
               class median    a=1        P-none vs raw none 0.3717 0.4020          0.9246  80.0000  70.0000            1.1429
               class median a free   P-own vs raw 2nd-moment 0.3717 0.4021          0.9243  90.0000  80.0000            1.1250
               class median a free P-rawsig vs raw rice-mean 0.3717 0.3717          1.0000  90.0000  90.0000            1.0000
               class median a free        P-none vs raw none 0.3717 0.4020          0.9245  80.0000  70.0000            1.1429
           voxel MAP median    a=1   P-own vs raw 2nd-moment 0.3717 0.3717          0.9999  90.0000  85.0000            1.0588
           voxel MAP median    a=1 P-rawsig vs raw rice-mean 0.3717 0.3717          0.9999  90.0000  90.0000            1.0000
           voxel MAP median    a=1        P-none vs raw none 0.3717 0.3717          1.0000  75.0000  75.0000            1.0000
           voxel MAP median a free   P-own vs raw 2nd-moment 0.3717 0.3717          0.9999  95.0000  82.5000            1.1515
           voxel MAP median a free P-rawsig vs raw rice-mean 0.3717 0.3717          0.9999  95.0000  90.0000            1.0556
           voxel MAP median a free        P-none vs raw none 0.3717 0.3717          0.9999  75.0000  75.0000            1.0000
voxel posterior-mean median    a=1   P-own vs raw 2nd-moment 0.3727 0.3773          0.9879  94.7659  88.8116            1.0670
voxel posterior-mean median    a=1 P-rawsig vs raw rice-mean 0.3735 0.3773          0.9899  95.2531  93.6750            1.0168
voxel posterior-mean median    a=1        P-none vs raw none 0.3742 0.3770          0.9927  81.6377  80.2767            1.0170
voxel posterior-mean median a free   P-own vs raw 2nd-moment 0.3778 0.3844          0.9828  92.9849  87.6910            1.0604
voxel posterior-mean median a free P-rawsig vs raw rice-mean 0.3773 0.3870          0.9748  93.5187  91.8073            1.0186
voxel posterior-mean median a free        P-none vs raw none 0.3766 0.3815          0.9872  81.2156  79.7886            1.0179
```

### 2e. Table (f), out of sample
```
##### (f) OUT OF SAMPLE
   CDMD a=1 class-median entry 58082: lib2 kio 75.0, rho 1.2455, V 0.7539, vi 0.9390
   predicted nine signals: [0.2899, 0.1651, 0.0971, 0.0574, 0.0384, 0.2043, 0.0882, 0.045, 0.0259]
   C2 sub-02 mag 2nd-moment: chi2_oos 50.357; own a=1 class-median chi2 0.846
      residuals/sigma_m: [2.535, 3.419, 3.342, 3.175, 3.046, -0.096, 0.25, 0.614, 1.127]
   C2 sub-03 mag 2nd-moment: chi2_oos 49.157; own a=1 class-median chi2 0.853
      residuals/sigma_m: [2.857, 3.51, 3.273, 2.986, 2.83, -0.083, 0.07, 0.418, 0.925]
   C2 sub-01raw mag 2nd-moment: chi2_oos 40.592; own a=1 class-median chi2 0.193
      residuals/sigma_m: [2.314, 3.272, 3.055, 2.734, 2.544, -0.907, -0.223, 0.132, 0.595]
   C2 sub-01pre mag 2nd-moment: chi2_oos 39.237; own a=1 class-median chi2 0.710
      residuals/sigma_m: [2.336, 3.296, 3.026, 2.638, 2.38, -0.936, -0.423, -0.25, 0.139]
   C2 sub-01pre mag rice-mean rawsig: chi2_oos 37.833; own a=1 class-median chi2 0.492
      residuals/sigma_m: [2.256, 3.209, 2.969, 2.599, 2.35, -1.019, -0.476, -0.275, 0.11]
   C2 sub-01pre mag none: chi2_oos 45.704; own a=1 class-median chi2 0.522
      residuals/sigma_m: [2.341, 3.343, 3.193, 2.948, 2.812, -0.877, -0.123, 0.42, 1.14]
```

### 2f. Table (g), tails
```
##### (g) TAILS: class median; V_ratio vs CDMD tail rows (old CSV)
              tail   mode               variant     n   kio      V  CDMD_n  CDMD_V  CDMD_kio  V_ratio  k_ratio
  cortex-like tail    a=1             C2 sub-02 13797  80.0 0.4706   22317  0.8153      90.0   0.5772   0.8889
  cortex-like tail    a=1             C2 sub-03 15993 105.0 0.4349   22317  0.8153      90.0   0.5334   1.1667
  cortex-like tail    a=1          C2 sub-01raw 17033  95.0 0.4021   22317  0.8153      90.0   0.4932   1.0556
  cortex-like tail    a=1    C2 sub-01pre P-own 15901 110.0 0.4021   22317  0.8153      90.0   0.4932   1.2222
  cortex-like tail    a=1 C2 sub-01pre P-rawsig 16127 110.0 0.4021   22317  0.8153      90.0   0.4932   1.2222
  cortex-like tail a free             C2 sub-02 13797 125.0 0.3717   22317  0.8153     100.0   0.4559   1.2500
  cortex-like tail a free             C2 sub-03 15993 110.0 0.4021   22317  0.8153     100.0   0.4933   1.1000
  cortex-like tail a free          C2 sub-01raw 17033 100.0 0.4021   22317  0.8153     100.0   0.4932   1.0000
  cortex-like tail a free    C2 sub-01pre P-own 15901 130.0 0.3437   22317  0.8153     100.0   0.4215   1.3000
  cortex-like tail a free C2 sub-01pre P-rawsig 16127 130.0 0.3437   22317  0.8153     100.0   0.4215   1.3000
striatum-like tail    a=1             C2 sub-02 24975  65.0 0.3716   14426  0.7537      45.0   0.4931   1.4444
striatum-like tail    a=1             C2 sub-03 24805  70.0 0.4021   14426  0.7537      45.0   0.5335   1.5556
striatum-like tail    a=1          C2 sub-01raw 20448  65.0 0.3716   14426  0.7537      45.0   0.4931   1.4444
striatum-like tail    a=1    C2 sub-01pre P-own 17480  75.0 0.3436   14426  0.7537      45.0   0.4558   1.6667
striatum-like tail    a=1 C2 sub-01pre P-rawsig 17231  75.0 0.3717   14426  0.7537      45.0   0.4931   1.6667
striatum-like tail a free             C2 sub-02 24975  70.0 0.3717   14426  0.7538      40.0   0.4931   1.7500
striatum-like tail a free             C2 sub-03 24805  70.0 0.4021   14426  0.7538      40.0   0.5334   1.7500
striatum-like tail a free          C2 sub-01raw 20448  70.0 0.3717   14426  0.7538      40.0   0.4931   1.7500
striatum-like tail a free    C2 sub-01pre P-own 17480  75.0 0.3717   14426  0.7538      40.0   0.4931   1.8750
striatum-like tail a free C2 sub-01pre P-rawsig 17231  75.0 0.3717   14426  0.7538      40.0   0.4931   1.8750
```

### 2g. Table (h), sanity
```
##### (h) SANITY
   C2 sub-02: class voxels 38772 (expect 38772); class-median a=1 mag 2nd-moment kio 70.0 (expect 70); V 0.402 (expect 0.402)  -> PASS
   C2 sub-03: class voxels 40798 (expect 40798); class-median a=1 mag 2nd-moment kio 90.0 (expect 90); V 0.372 (expect 0.372)  -> PASS
   overall: PASS
```


## 4. Anything unexpected (flagged, not fixed, not interpreted)

1. **Ventricle fallback used in all four files.** The eroded ventricle set has 0 voxels in every file, so the specified fallback `vent = csf & deep` was used: 6 voxels (sub-01raw), 1 voxel (sub-01pre), 3 (sub-02), 5 (sub-03). Every CSF diffusivity and every floor value in section 1 rests on those 1 to 6 voxels, so they are not reliable estimates. The printed WARNING lines are in the log.
2. **Ventricle CSF diffusivities are below the range written in the preregistration.** The preregistration calls PRE uninterpretable if eroded-ventricle diffusivity lies outside 2.8 to 3.5 um^2/ms. Here sub-01pre gives 2.638 (short, LS), 2.524 (short, two-point) and 2.611 (long); the ventricle set is 1 voxel. The unrestricted csf-like median apparent diffusivity (step A, section 2a) is 2.80 to 2.86 in all four files. Flagged only.
3. **Floor values are not at the pure-noise expectation.** For sub-01raw, m/s is 0.84 to 0.88 and sqrt(msq)/s is 0.92 to 1.00, against 1.2533 and 1.4142 for pure Rayleigh noise. For sub-02 and sub-03, m/s is about 1.2 to 1.4 and sqrt(msq)/s about 1.37 to 1.63. This is on 1 to 6 voxels.
4. **F = 0.812893 falls outside both preregistered branches.** The preregistration defines F < 0.5 and 0.5 <= F < 0.8. F = 0.81 is in neither, so the preregistration does not say which branch applies. Flagged; no branch was chosen.
5. **R_sigma = 0.926405 is not below 0.5.** The preregistration's fallback (register the raw sigma map to PRE) is therefore not triggered. P-rawsig used sigma / R_sigma as the specification requires.
6. **Masks differ between raw and preprocessed.** The brain mask has 98468 voxels for sub-01raw and 89792 for sub-01pre (each from its own b0). The voxelwise sigma ratio uses the intersection of the two masks, 86469 voxels; the median of that ratio is 0.958332.
7. **Rule-voxel counts for the rawsig variant differ from the own-sigma variant.** The rice-mean rule on raw-level sigma selects 34970 voxels; the own-sigma rule selects 33381; overlap 33295. Both are above 10,000.
8. **No NaN, no crash, no assertion failure.** The step-B assertion (own-sigma class count equals step A) passed. The minimum class count is 33381. Sanity (h) PASS for sub-02 and sub-03.
9. **Reading the log.** Script 2's stdout is block-buffered when redirected, so the log showed nothing until the run finished. This had no effect on results.
10. **Denominators match the specification.** CDMD class-median a=1: V 0.7539, kio 75, entry 58082. Class-median a free: V 0.8822, kio 60. Out-of-sample library values at entry 58082: kio 75, rho 1.2455, V 0.7539, vi 0.9390.

## 5. Files

- Report: `analysis/post_abstract_strategy/agent_reports/P3_preproc_fits.md`
- Scripts: `analysis/post_abstract_strategy/probes/c2_sub01_noise_diag.py`, `analysis/post_abstract_strategy/probes/window_test_preproc.py`
- Logs and outputs: `analysis/post_abstract_strategy/work/c2_sub01_noise_diag.log`, `work/c2_sub01_noise_diag.json`, `work/preproc_test.log`, `work/preproc_test_fits.csv`, `work/preproc_test_signals.csv`, `work/preproc_test_ratios.csv`
