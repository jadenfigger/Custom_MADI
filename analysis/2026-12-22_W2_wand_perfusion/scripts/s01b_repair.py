"""Technical repair (AMENDMENTS.md, T1), blind to diffusion. Rule: first pass has perfusion-GM r < 0.40, or alignment shift > 5 mm, or lower AP/PA agreement after distortion
correction, or phase encoding along image i. The prior centre is moved to a wide search result (z -45..45 mm), and the field map is read in the anatomical frame if that improves AP/PA agreement."""
import sys
from s01_perfusion import *
def wide(s):
    d = OUT/s; T, Ta = anat.labels(s); M31 = np.loadtxt(d/'ses03T1_to_ses02T1.txt'); c, aff = load(d/'cbf.nii.gz'); m, _ = load(d/'m0.nii.gz'); mk = np.isfinite(c)&(m > .4*np.nanpercentile(m, 98)); ijk = np.argwhere(mk); y = np.clip(c[mk], *np.percentile(c[mk], [5, 95])); y = (y-y.mean())/y.std(); w = apply(aff, ijk); c0 = w.mean(0); vs = np.linalg.norm(Ta[:3,:3], axis=0)
    soft = [gaussian_filter(k.astype(np.float32), 1.6/vs) for k in (((T >= 1000)&(T < 3000))|np.isin(T, anat.DEEP), np.isin(T, anat.WM), np.isin(T, anat.VENT))]; iv = np.linalg.inv(Ta)
    def ev(x): f = np.stack([map_coordinates(k, apply(iv@M31@rigid(x, c0), w).T, order=1) for k in soft]+[np.ones(len(y))], 1); return float(((y-f@np.linalg.lstsq(f, y, rcond=None)[0])**2).mean())
    g = sorted((ev(np.r_[0, 0, 0, 0, b, a]), a, b) for a in np.arange(-45, 46, 5.) for b in (-10., 0., 10.))[:3]; r = min((minimize(ev, np.r_[0, 0, 0, 0, b, a], method='Powell', options=dict(xtol=.05, ftol=1e-5, maxiter=6)) for _, a, b in g), key=lambda r: r.fun); return rigid(r.x, c0), r.x, ev(np.zeros(6)), r.fun
for s in sys.argv[1:]:
    q0 = json.load(open(OUT/s/'qc.json')); pre, x, e0, e1 = wide(s); q = main(s, pre, False); a = q['ap_pa_corr']['minus']
    if a < q['ap_pa_corr']['none']+.03: q2 = main(s, pre, True); q = q2 if q2['ap_pa_corr']['minus'] > a else main(s, pre, False)
    print(s, 'moved', x.round(1).tolist(), 'cost', round(e0, 3), round(e1, 3), '| perf-GM', round(q0['perf_gm_corr'], 3), '->', round(q['perf_gm_corr'], 3), '| AP/PA', round(q0['ap_pa_corr']['minus'], 3), '->', round(q['ap_pa_corr']['minus'], 3), 'field_moved', q['field_moved'], 'ok', flush=True)
