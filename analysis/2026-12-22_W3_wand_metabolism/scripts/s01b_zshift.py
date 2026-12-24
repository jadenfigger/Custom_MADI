"""Vertical offset between the published CBF maps and anatomy, per person (rest + visual CBF, tissue fractions only). Sensitivity input."""
from concurrent.futures import ProcessPoolExecutor
from common import *
G = np.arange(-2, 6.01, 1.)
def run(s):
    q = pd.read_csv(OUT/'registration_qc.csv').set_index('participant_id'); T, Ta = anat.labels(s); R = np.zeros(len(G))
    for c in CONDS:
        im = nib.load(SHARE/s/c/'cbf0_est.nii.gz'); M = np.loadtxt(OUT/f"xfm/{s}_{c}_via{int(q.at[s, c+'_target']):02d}.txt")
        for i, d in enumerate(G): D = np.eye(4); D[2, 3] = d; R[i] += tissue_r2(im, D @ M, T, Ta, 2)/2
    i = int(np.clip(R.argmax(), 1, len(G)-2)); a, b, c = R[i-1:i+2]; return dict(participant_id=s, dz=float(np.clip(G[i] + .5*(a-c)/(a-2*b+c), -2, 6)), r2_at_0=R[2], r2_best=R.max())
if __name__ == '__main__':
    ids = pd.read_csv(OUT/'registration_qc.csv').participant_id
    with ProcessPoolExecutor(3) as ex: d = pd.DataFrame(ex.map(run, ids))
    d.to_csv(OUT/'zshift.csv', index=False); print(d.round(3).to_string())
