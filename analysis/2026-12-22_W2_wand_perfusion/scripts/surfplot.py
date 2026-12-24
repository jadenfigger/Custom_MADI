"""DKT parcel maps on the inflated fsaverage5 surface (matplotlib only)."""
from w2common import *
from c3lib import gii, NM, EXT, read_annot
from scipy.spatial import ConvexHull
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
_c = {}
def mesh(h):
    if h not in _c:
        s = gii(NM/f'atlases/fsaverage/tpl-fsaverage_den-164k_hemi-{h}_sphere.surf.gii')[0][:10242]; f = ConvexHull(s).simplices; nn = np.cross(s[f[:, 1]]-s[f[:, 0]], s[f[:, 2]]-s[f[:, 0]]); fl = (nn*s[f].mean(1)).sum(1) < 0; f[fl] = f[fl][:, ::-1]; v = gii(NM/f'atlases/fsaverage/tpl-fsaverage_den-164k_hemi-{h}_inflated.surf.gii')[0][:10242]; lab = read_annot(EXT/f"parc/fsaverage5.{dict(L='lh', R='rh')[h]}.aparc.DKTatlas.annot"); sul = gii(NM/f'atlases/fsaverage/tpl-fsaverage_den-164k_hemi-{h}_desc-sulc_midthickness.shape.gii')[0][:10242]; _c[h] = (v, f, lab, sul)
    return _c[h]
def draw(ax, h, view, vals, cmap, vmin, vmax):
    v, f, lab, sul = mesh(h); sg = (-1 if view == 'lat' else 1)*(1 if h == 'L' else -1); f = f[np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])[:, 0]*sg > 0]; d = v[:, 0]*sg; x = v[:, 1]*(-1 if (view == 'lat') == (h == 'L') else 1); y = v[:, 2]; val = np.array([vals.get(f'{h}_{l}', np.nan) for l in lab]); lf = lab[f]; maj = np.where(lf[:, 1] == lf[:, 2], lf[:, 1], lf[:, 0]); fv = np.array([vals.get(f'{h}_{l}', np.nan) for l in maj]); n = np.cross(np.c_[x, y, d][f[:, 1]]-np.c_[x, y, d][f[:, 0]], np.c_[x, y, d][f[:, 2]]-np.c_[x, y, d][f[:, 0]]); sh = np.abs(n[:, 2])/np.linalg.norm(n, axis=1); col = plt.get_cmap(cmap)(np.clip((fv-vmin)/(vmax-vmin), 0, 1)); col[~np.isfinite(fv)] = [.86, .86, .85, 1]; col[:, :3] *= (.62+.38*sh)[:, None]; o = np.argsort(d[f].mean(1)); ax.add_collection(PolyCollection(np.stack([x[f], y[f]], -1)[o], facecolors=col[o], edgecolors=col[o], linewidths=.15)); edge = (lf != lf[:, :1]).any(1); vis = edge&(d[f].mean(1) > np.percentile(d, 45)); ax.add_collection(PolyCollection(np.stack([x[f], y[f]], -1)[vis], facecolors=(1, 1, 1, .45), edgecolors='none')); ax.set_xlim(x.min()-3, x.max()+3); ax.set_ylim(y.min()-3, y.max()+3); ax.set_aspect('equal'); ax.axis('off')
def row(axs, vals, cmap, vmin, vmax):
    for ax, (h, w) in zip(axs, (('L', 'lat'), ('L', 'med'), ('R', 'med'), ('R', 'lat'))): draw(ax, h, w, vals, cmap, vmin, vmax)
if __name__ == '__main__':
    import pandas as pd; r = pd.read_csv(C3/'derived/parcels_DKT.csv'); f, a = plt.subplots(1, 4, figsize=(11, 2.6)); row(a, dict(zip(r.hemi+'_'+r.region, r.t1wt2w)), 'viridis', r.t1wt2w.min(), r.t1wt2w.max()); f.savefig(P2/'surftest.png', dpi=80)
