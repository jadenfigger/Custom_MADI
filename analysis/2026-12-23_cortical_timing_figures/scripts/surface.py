"""Orthographic z-buffer renderer for parcel values on the public fsaverage-164k inflated template."""
import sys, numpy as np, nibabel as nib, numba as nb
from scipy import sparse
from scipy.ndimage import binary_dilation
from common import C3
sys.path.insert(0, str(C3 / "scripts")); sys.dont_write_bytecode = True
from c3lib import load_parc, gii, NM, EXCLUDE

@nb.njit(cache=False)
def raster(P, tri, W, H):
    z = np.full((H, W), -1e9); face = np.full((H, W), -1, np.int64); bc = np.zeros((H, W, 3))
    for f in range(tri.shape[0]):
        a, b, c = P[tri[f, 0]], P[tri[f, 1]], P[tri[f, 2]]; d = (b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])
        if d == 0: continue
        x0 = max(int(np.floor(min(a[0], b[0], c[0]))), 0); x1 = min(int(np.ceil(max(a[0], b[0], c[0]))), W-1)
        y0 = max(int(np.floor(min(a[1], b[1], c[1]))), 0); y1 = min(int(np.ceil(max(a[1], b[1], c[1]))), H-1)
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                w1 = ((x-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(y-a[1])) / d; w2 = ((b[0]-a[0])*(y-a[1]) - (x-a[0])*(b[1]-a[1])) / d; w0 = 1-w1-w2
                if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9: continue
                q = w0*a[2] + w1*b[2] + w2*c[2]
                if q > z[y, x]: z[y, x] = q; face[y, x] = f; bc[y, x, 0] = w0; bc[y, x, 1] = w1; bc[y, x, 2] = w2
    return face, bc

class Hemi:
    def __init__(s, h):
        v, t = gii(NM / f"atlases/fsaverage/tpl-fsaverage_den-164k_hemi-{h}_inflated.surf.gii"); s.v, s.t = v.astype(float), t.astype(np.int64); s.h = h
        s.sulc = np.load(C3 / "derived/vertex_maps_fsaverage164k.npz")[f"{h}_sulc"]; n = len(v)
        fn = np.cross(s.v[t[:, 1]]-s.v[t[:, 0]], s.v[t[:, 2]]-s.v[t[:, 0]]); vn = np.zeros_like(s.v)
        for k in range(3): np.add.at(vn, t[:, k], fn)
        s.n = vn / np.linalg.norm(vn, axis=1, keepdims=True); i, j = t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel()
        A = sparse.csr_matrix((np.ones(len(i)*2), (np.r_[i, j], np.r_[j, i])), (n, n)); A.data[:] = 1; s.A = A + sparse.eye(n); s.lab = {}; s.view = {}
    def labels(s, atlas, it=6):
        """Atlas names per vertex. Borders are smoothed for display only (iterated neighbourhood majority)."""
        if atlas not in s.lab:
            nm = np.array([str(x) for x in load_parc(atlas, s.h)]); nm[np.isin(nm, list(EXCLUDE))] = "unknown"; u, k = np.unique(nm, return_inverse=True)
            O = sparse.csr_matrix((np.ones(len(k)), (np.arange(len(k)), k)), (len(k), len(u))).toarray()
            for _ in range(it): O = s.A @ O; O /= O.sum(1, keepdims=True)
            s.lab[atlas] = u[O.argmax(1)]
        return s.lab[atlas]
    def project(s, view, W):
        if (view, W) not in s.view:
            out = -1 if s.h == "L" else 1; sx = out if view == "lateral" else -out       # camera on +x (sx=1) or -x side
            P = np.stack([sx * s.v[:, 1], -s.v[:, 2], sx * s.v[:, 0]], 1); lo, hi = P.min(0), P.max(0); m = .02 * (hi[0]-lo[0]); k = (W-1) / (hi[0]-lo[0]+2*m)
            P[:, 0] = (P[:, 0]-lo[0]+m)*k; P[:, 1] = (P[:, 1]-lo[1]+m)*k; H = int(np.ceil((hi[1]-lo[1]+2*m)*k)); P[:, 2] *= k
            f, b = raster(P, s.t, W, H); s.view[view, W] = (f, b, sx)
        return s.view[view, W]
    def render(s, atlas, value, cmap, norm, view, W=1000, missing=(), outline=(), ss=2):
        """value: {parcel: number}. outline: [(set of parcels, colour)]. Returns RGBA image."""
        f, b, sx = s.project(view, W*ss); on = f >= 0; T = s.t[np.where(on, f, 0)]; near = np.take_along_axis(T, b.argmax(-1)[..., None], -1)[..., 0]
        lab = np.where(on, s.labels(atlas)[near], ""); rgb = np.ones(lab.shape + (3,)); names = np.unique(lab[on])
        for p in names:
            q = lab == p
            if p in value and np.isfinite(value[p]): rgb[q] = cmap(norm(value[p]))[:3]
            elif p in missing:
                yy, xx = np.nonzero(q); stripe = ((xx + yy) // (7*ss)) % 2 == 0; rgb[yy, xx] = np.where(stripe[:, None], .45, .80)
            else: rgb[q] = .90                                                          # medial wall / not in atlas
        n = np.einsum("...k,...kj->...j", b, s.n[T]); L = np.array([sx*.86, .15*sx, .48]); shade = .80 + .24*np.clip(n @ L, 0, 1); su = (b * s.sulc[T]).sum(-1)
        shade *= np.where(su > 0, .945, 1.0); rgb = np.clip(rgb * shade[..., None], 0, 1)
        def edge(m, r):
            e = np.zeros(m.shape, bool); e[:, 1:] |= m[:, 1:] != m[:, :-1]; e[1:] |= m[1:] != m[:-1]; e &= on; return binary_dilation(e, iterations=r) & on if r else e
        code = np.unique(lab, return_inverse=True)[1].reshape(lab.shape); rgb[edge(code, 1)] = .32
        for st, c in outline: rgb[edge(np.isin(lab, list(st)), 3*ss)] = c
        sil = binary_dilation(on, iterations=ss) & ~on; a = (on | sil).astype(float); rgb[sil] = .35
        x = np.dstack([rgb*a[..., None], a]); h, w = (x.shape[0]//ss)*ss, (x.shape[1]//ss)*ss; x = x[:h, :w].reshape(h//ss, ss, w//ss, ss, 4).mean((1, 3))
        x[..., :3] = np.divide(x[..., :3], x[..., 3:], out=np.ones_like(x[..., :3]), where=x[..., 3:] > 0); return np.clip(x, 0, 1)
