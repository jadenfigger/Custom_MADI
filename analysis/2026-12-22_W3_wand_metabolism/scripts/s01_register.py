"""Map -> ses-02 T1w transforms and proof of which T1w the published matrices refer to. Uses CBF (never CMRO2, OEF or any visual-minus-rest value)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from common import *
def run(s):
    done = OUT/f'xfm/{s}.json'
    if done.exists(): return json.loads(done.read_text())
    T, Ta = anat.labels(s); r = dict(participant_id=s); T2 = nib.load(t1(s, '02')); X = {'02': np.eye(4)}
    for ses in ('03', '04', '05'):
        p = t1(s, ses)
        if p and p.parent.parent.parent.parent == RAW: 
            i = nib.load(p); X[ses] = anat.ants_rigid(T2.get_fdata(dtype=np.float32), T2.affine, i.get_fdata(dtype=np.float32), i.affine, OUT/f'tmp_{s}_{ses}')
    for c in CONDS:
        d = SHARE/s/c; img = nib.load(d/'cbf0_est.nii.gz')
        for ses, A in X.items():
            M = A @ flirt_world(d/'cbf0_est_to_MPRAGEspace.mat', img, nib.load(t1(s, ses))); r[f'{c}_r2_{ses}'] = tissue_r2(img, M, T, Ta)
            np.savetxt(OUT/f'xfm/{s}_{c}_via{ses}.txt', M)
        best = max(X, key=lambda k: r[f'{c}_r2_{k}']); r[f'{c}_target'] = best; M = np.loadtxt(OUT/f'xfm/{s}_{c}_via{best}.txt')
        for ax, nm in enumerate('xyz'):       # does a 4 mm displacement make the fit worse in both directions?
            for sg in (-4, 4): D = np.eye(4); D[ax, 3] = sg; r[f'{c}_r2_{nm}{sg:+d}'] = tissue_r2(img, D @ M, T, Ta)
    done.write_text(json.dumps(r)); return r
if __name__ == '__main__':
    (OUT/'xfm').mkdir(exist_ok=True); ids = sys.argv[1:] or [s for s in RELEASE_IDS if (W0/f'fastsurfer/{s}/mri').exists()]
    with ProcessPoolExecutor(2) as ex: d = pd.DataFrame(ex.map(run, ids))
    d.to_csv(OUT/('registration_qc.csv' if not sys.argv[1:] else 'registration_pilot.csv'), index=False); print(d.round(3).to_string())
