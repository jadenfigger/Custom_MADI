import json, os
import numpy as np, nibabel as nib
ROOT = "data/subjects/connectome2_ds008771"
REGEN = "data/external/ds008771_labels_regen/labels"
DKT = {2:"caudalanteriorcingulate",3:"caudalmiddlefrontal",5:"cuneus",6:"entorhinal",7:"fusiform",8:"inferiorparietal",9:"inferiortemporal",
 10:"isthmuscingulate",11:"lateraloccipital",12:"lateralorbitofrontal",13:"lingual",14:"medialorbitofrontal",15:"middletemporal",16:"parahippocampal",
 17:"paracentral",18:"parsopercularis",19:"parsorbitalis",20:"parstriangularis",21:"pericalcarine",22:"postcentral",23:"posteriorcingulate",24:"precentral",
 25:"precuneus",26:"rostralanteriorcingulate",27:"rostralmiddlefrontal",28:"superiorfrontal",29:"superiorparietal",30:"superiortemporal",31:"supramarginal",
 34:"transversetemporal",35:"insula"}
CODES = sorted(DKT); NAMES = [DKT[c] for c in CODES]
WM = (2, 41, 77); CSF = (0, 4, 5, 14, 15, 24, 31, 43, 44, 63); VENT = (4, 43)
CONTEXT = {"white_matter": (2, 41), "thalamus": (10, 49), "caudate": (11, 50), "putamen": (12, 51), "hippocampus": (17, 53)}
VISITS = [(s, e) for s in range(1, 8) for e in (1, 2)]
def tag(s, e): return f"sub-{s:02d}_ses-{e:02d}"
def deriv(s, e): return f"{ROOT}/derivatives/preproc/sub-{s:02d}/ses-{e:02d}/"
def dwi_base(s, e): return deriv(s, e) + f"dwi/{tag(s, e)}_desc-preproc_dwi"
def t1_path(s, e): return f"{ROOT}/sub-{s:02d}/ses-{e:02d}/anat/{tag(s, e)}_T1w.nii.gz"
def released(s, e, kind):
    p = {"dwi": f"dwi/{tag(s,e)}_space-dwi_desc-dktaparcaseg_dseg.nii.gz", "t1": f"anat/{tag(s,e)}_space-T1w_desc-dktaparcaseg_dseg.nii.gz"}[kind]
    return deriv(s, e) + p
def label_path(s, e, kind):
    """Released file if present, else the regenerated one. Returns (path, source)."""
    p = released(s, e, kind)
    return (p, "released") if os.path.exists(p) else (f"{REGEN}/{tag(s,e)}_{kind}.nii.gz", "regenerated")
def load_int(p):
    i = nib.load(p); return i, np.asarray(i.dataobj).astype(np.int32)
def fslmat(img):
    z = np.diag([*map(float, img.header.get_zooms()[:3]), 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        f = np.eye(4); f[0, 0] = -1; f[0, 3] = img.shape[0] - 1; z = z @ f
    return z
def vox2t1world(s, e, scale=True):
    """DWI voxel -> T1w world matrix, from the released dwi->T1w matrix, the inverse of T1w->dwi, or the regenerated one."""
    D, R = nib.load(dwi_base(s, e) + ".nii.gz"), nib.load(t1_path(s, e)); b = deriv(s, e) + f"dwi/{tag(s,e)}_"
    f, g = b + "from-dwi_to-T1w_mode-image_xfm.mat", b + "from-T1w_to-dwi_mode-image_xfm.mat"
    rd = lambda p: np.vstack([np.loadtxt(p).reshape(-1, 4)[:3], [0, 0, 0, 1]])
    if os.path.exists(f): M, src = rd(f), "released"
    elif os.path.exists(g): M, src = np.linalg.inv(rd(g)), "released_inverse"
    else: M, src = None, "regenerated"
    X = np.loadtxt(f"{REGEN}/{tag(s,e)}_vox2t1world.txt") if M is None else R.affine @ np.linalg.inv(fslmat(R)) @ M @ fslmat(D)
    if not scale or label_path(s, e, "t1")[1] != "released": return X, src
    return with_scale(X, nib.load(label_path(s, e, "t1")[0])), src
def with_scale(X, T, k=1.012):
    """DEVIATIONS D2 and D4 (released T1w labels only): isotropic scale about the centroid of all T1w labels."""
    a = np.asarray(T.dataobj) > 0; c = nib.affines.apply_affine(T.affine, np.argwhere(a[::4, ::4, ::4]).mean(0) * 4)
    S = np.eye(4); S[:3, :3] *= k; S[:3, 3] = c * (1 - k); return S @ X
def lookup(a, inv_affine, pts):
    """Nearest label at world points (3,N)."""
    q = np.rint(inv_affine[:3, :3] @ pts + inv_affine[:3, 3:]).astype(int)
    ok = np.all((q >= 0) & (q < np.array(a.shape)[:, None]), 0); o = np.zeros(pts.shape[1], np.int32)
    o[ok] = a[q[0, ok], q[1, ok], q[2, ok]]; return o
