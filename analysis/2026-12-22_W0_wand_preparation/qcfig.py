"""QC overlay: tissue borders from T1w labels on corrected b0, MD, and S6000. usage: qcfig.py sub-XXXXX"""
import sys, numpy as np, nibabel as nib, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from account import PRIVATE
def main(s):
    D = PRIVATE / 'maps' / s; L = lambda k: nib.load(D / f'{k}.nii.gz').get_fdata(); b0, md, s6, gm, wm = (L(k) for k in ('b0_mean', 'MD', 'S_6000', 'frac_gm', 'frac_wm')); mk = np.isfinite(b0)
    z = np.flatnonzero(mk.any((0, 1))); y = np.flatnonzero(mk.any((0, 2))); cuts = [(2, int(z[0]+.45*len(z))), (2, int(z[0]+.75*len(z))), (1, int(y[0]+.25*len(y))), (1, int(y[0]+.55*len(y)))]
    f, ax = plt.subplots(3, 4, figsize=(13, 10), facecolor='k')
    for r, (v, hi, n) in enumerate(((b0, np.nanpercentile(b0, 98), 'b0'), (md, 2e-3, 'MD'), (s6, .25, 'S6000/S0'))):
        for c, (axis, i) in enumerate(cuts):
            t = lambda x: np.rot90(np.take(x, i, axis)); a = ax[r, c]; a.imshow(np.nan_to_num(t(v)), cmap='gray', vmin=0, vmax=hi); a.contour(t(wm), [.5], colors='#ffb000', linewidths=.6); a.contour(t(gm)+t(wm), [.5], colors='#40c0ff', linewidths=.6); a.axis('off'); a.set_title(n if c == 0 else '', color='w', fontsize=9)
    f.suptitle(s, color='w'); (PRIVATE / 'qc_figures').mkdir(exist_ok=True); f.tight_layout(); f.savefig(PRIVATE / 'qc_figures' / f'{s}.png', dpi=75); plt.close(f)
if __name__ == '__main__': main(sys.argv[1])
