"""Statistics for W2. Arrays are people x parcels with NaN for missing cells."""
import numpy as np
from w2common import *
from c3lib import spin_perms, moran_basis, null_test, pcorr, rk, lobe_cv

def clip4(X):
    m = np.nanmedian(X, 0); s = 1.4826*np.nanmedian(np.abs(X-m), 0); return np.where(np.isfinite(X), np.clip(X, m-4*s, m+4*s), np.nan)
def additive(X, it=60):
    """Two-way additive fit with missing cells. Returns person effect u (mean 0), parcel effect a, residual e (0 where missing)."""
    ok = np.isfinite(X); Z = np.where(ok, X, 0.); u = np.zeros(X.shape[0]); a = np.nanmean(X, 0)
    for _ in range(it):
        u = ((Z-a*ok).sum(1))/ok.sum(1); u = u-u.mean(); an = ((Z-u[:, None]*ok).sum(0))/ok.sum(0)
        if np.abs(an-a).max() < 1e-12: a = an; break
        a = an
    return u, a, np.where(ok, X-u[:, None]-a, 0.)
def zc(E):  s = E.std(0); return E/np.where(s > 0, s, 1)          # unit SD per parcel (columns already mean 0)
def ols_resid(y, Z):  return y-Z@np.linalg.lstsq(Z, y, rcond=None)[0]

# ---------------------------------------------------------------- B
def idio(Y, X, C, n_perm=5000, n_boot=2000, seed=0, w=None):
    """Pooled partial r of idiosyncratic (double-centred, unit SD per parcel) Y and X given covariate arrays C. Null: whole-person maps of the residual
    predictor reassigned between people. w: optional weights people x parcels."""
    rng = np.random.default_rng(seed); n, p = Y.shape; W = np.ones((n, p)) if w is None else w/np.mean(w); sw = np.sqrt(W).ravel()
    ey = zc(additive(Y)[2]); ex = zc(additive(X)[2]); Zc = [zc(additive(c)[2]) for c in C]
    D = np.stack([ey, ex, *Zc], -1)*sw.reshape(n, p)[..., None]; G = np.einsum('npi,npj->nij', D, D)
    def pr(g):
        if g.shape[-1] > 2: g = g[..., :2, :2]-np.einsum('...ij,...jk->...ik', g[..., :2, 2:], np.linalg.solve(g[..., 2:, 2:], np.swapaxes(g[..., :2, 2:], -1, -2)))
        return g[..., 0, 1]/np.sqrt(g[..., 0, 0]*g[..., 1, 1])
    obs = float(pr(G.sum(0))); Z = D[..., 2:].reshape(n*p, -1); ry, rx = (ols_resid(D[..., k].ravel(), Z) if Z.shape[1] else D[..., k].ravel() for k in (0, 1)); ry, rx = ry.reshape(n, p), rx.reshape(n, p)
    K = rx@ry.T/np.sqrt((rx**2).sum()*(ry**2).sum()); P = np.argsort(rng.random((n_perm, n)), 1); nul = K[P, np.arange(n)].sum(1); pv = (1+(np.abs(nul) >= abs(obs)-1e-12).sum())/(1+n_perm)
    ci = [np.nan]*2; bs = None
    if n_boot: B = rng.integers(0, n, (n_boot, n)); bs = pr(np.stack([G[b].sum(0) for b in B])); ci = np.percentile(bs, [2.5, 97.5]).tolist()
    return dict(r=obs, p=float(pv), lo=ci[0], hi=ci[1], null_sd=float(nul.std()), n=n, n_parcels=p), bs

def person(y, x, C, n_perm=10000, n_boot=2000, seed=0):
    """Person-level partial r with Freedman-Lane permutation. C: list of 1-D covariates."""
    rng = np.random.default_rng(seed); n = len(y); Z = np.column_stack([np.ones(n), *C]); H = np.eye(n)-Z@np.linalg.pinv(Z); ry, rx = H@y, H@x; r = lambda a, b: (a@b)/np.sqrt((a**2).sum(-1)*(b@b)); obs = float(r(ry, rx))
    P = np.argsort(rng.random((n_perm, n)), 1); E = ry[P]@H; nul = r(E, rx); pv = (1+(np.abs(nul) >= abs(obs)-1e-12).sum())/(1+n_perm); bs = []
    for b in rng.integers(0, n, (n_boot, n)):
        Zb = Z[b]; q, _ = np.linalg.qr(Zb); a, c = y[b], x[b]; a = a-q@(q.T@a); c = c-q@(q.T@c); bs.append(a@c/np.sqrt((a@a)*(c@c)))
    bs = np.array(bs); return dict(r=obs, p=float(pv), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=n), bs

def parcelwise(Y, X, Cp, Ca, n_perm=5000, seed=0):
    """Between-person partial r in every parcel. Cp: person covariates; Ca: parcel-specific covariate arrays. max-|r| family-wise p."""
    rng = np.random.default_rng(seed); n, p = Y.shape; P = np.argsort(rng.random((n_perm, n)), 1); obs = np.empty(p); N = np.empty((n_perm, p)); f = lambda V: np.where(np.isfinite(V), V, np.nanmean(V, 0)); Y, X = f(Y), f(X); Ca = [f(c) for c in Ca]
    for j in range(p):
        Z = np.column_stack([np.ones(n), *Cp, *[c[:, j] for c in Ca]]); H = np.eye(n)-Z@np.linalg.pinv(Z); ry, rx = H@Y[:, j], H@X[:, j]; obs[j] = ry@rx/np.sqrt((ry@ry)*(rx@rx)); E = ry[P]@H; N[:, j] = E@rx/np.sqrt((E**2).sum(1)*(rx@rx))
    pu = (1+(np.abs(N) >= np.abs(obs)).sum(0))/(1+n_perm); pf = (1+(np.abs(N).max(1)[:, None] >= np.abs(obs)).sum(0))/(1+n_perm); return obs, pu, pf

# ---------------------------------------------------------------- A
class Spatial:
    def __init__(s, sph, mid, hemi, lobe, n=5000, seed=20261222): s.perms = spin_perms(sph, hemi, n, seed); s.V = moran_basis(mid, hemi); s.lobe = lobe; s.seed = seed
    def test(s, t, X, Z=None):
        """Spearman (partial) r of map t with columns of X. Returns r, p spin, p Moran, family-wise versions."""
        T = rk(t); X = np.column_stack([rk(x) for x in X.T]); Z = None if Z is None else np.column_stack([rk(z) for z in Z.T]); o, p, pf = null_test(T, X, Z, s.perms); _, q, qf = null_test(T, X, Z, s.perms, s.V, s.seed); base = np.empty((len(T), 0)) if Z is None else Z; c0 = lobe_cv(T, base, s.lobe)
        return dict(r=o, p_spin=p, p_moran=q, p_spin_fwe=pf, p_moran_fwe=qf, dR2_lobeCV=np.array([lobe_cv(T, np.column_stack([base, x]), s.lobe)-c0 for x in X.T]))

# ---------------------------------------------------------------- C
LAMS = np.array([1e-3, 1e-2, .1, .3, 1, 3, 10, 100])      # x number of rows (ridge penalty per observation is LAM/10)
def _ridge(G, g, n, lam):  k = G.shape[-1]; return np.linalg.solve(G+lam/10*n*np.eye(k), g[..., None])[..., 0]
def cv(Y, F, age_sex, folds, extra_person=None):
    """F: list of people x parcel feature arrays; age_sex / extra_person: people x k person-only features. Target: Y minus training parcel means, split
    exactly into a person-wide and an idiosyncratic part, each predicted by its own ridge (inner 5-fold penalty choice). Returns per-person squared errors."""
    n, p = Y.shape; Pn = age_sex if extra_person is None else np.column_stack([age_sex, extra_person]); out = np.zeros((n, 4)); nf = len(F); FA = np.stack(F, -1) if nf else np.zeros((n, p, 0))
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te); D = Y-np.nanmean(Y[tr], 0); D = np.where(np.isfinite(D), D, 0.); ty = D.mean(1); ey = D-ty[:, None]
        X = FA-np.nanmean(FA[tr], 0); X = np.where(np.isfinite(X), X, 0.); tx = X.mean(1); ex = X-tx[:, None]
        A = np.column_stack([Pn, tx]); mu, sd = A[tr].mean(0), A[tr].std(0); A = (A-mu)/np.where(sd > 0, sd, 1); inner = np.array_split(tr, 5)
        def fit(Gi, gi, yy, cnt):
            """Gi, gi: per-person Gram and cross-products; choose the penalty by inner CV (SSE from Grams), refit on all training people."""
            GT, gT = Gi[tr].sum(0), gi[tr].sum(0); sse = np.zeros(len(LAMS))
            for v in inner:
                Gv, gv = Gi[v].sum(0), gi[v].sum(0); nn = cnt*(len(tr)-len(v))
                for a, l in enumerate(LAMS): b = _ridge(GT-Gv, gT-gv, nn, l); sse[a] += b@Gv@b-2*b@gv
            return _ridge(GT, gT, cnt*len(tr), LAMS[sse.argmin()])
        b = fit(np.einsum('ni,nj->nij', A, A), A*ty[:, None], ty, 1); out[te, 0] = p*(ty[te]-A[te]@b)**2; out[te, 1] = p*ty[te]**2
        if nf:
            E = ex/np.where(ex[tr].std((0, 1)) > 0, ex[tr].std((0, 1)), 1); b = fit(np.einsum('npi,npj->nij', E, E), np.einsum('npi,np->ni', E, ey), ey, p); out[te, 2] = ((ey[te]-E[te]@b)**2).sum(1)
        else: out[te, 2] = (ey[te]**2).sum(1)
        out[te, 3] = (ey[te]**2).sum(1)
    return out
def folds(n, rep, k=10): return np.array_split(np.random.default_rng(1000+rep).permutation(n), k)
def r2(o): return dict(total=1-(o[:, 0]+o[:, 2]).sum()/(o[:, 1]+o[:, 3]).sum(), person=1-o[:, 0].sum()/o[:, 1].sum(), idio=1-o[:, 2].sum()/o[:, 3].sum())
def incremental(Y, base, add, AS, EP, reps=20, n_perm=1000, n_boot=2000, seed=0, perm_reps=2):
    """dR2 of adding `add` to `base` in people-grouped CV; people bootstrap of paired losses; permutation of the part of `add` unexplained by base."""
    n = len(Y); FF = [folds(n, r) for r in range(reps)]; O1 = np.stack([cv(Y, base, AS, f, EP) for f in FF]); O2 = np.stack([cv(Y, base+[add], AS, f, EP) for f in FF]); a, b = O1.mean(0), O2.mean(0); m1, m2 = r2(a), r2(b); res = {f'R2_base_{k}': m1[k] for k in m1}; res.update({f'R2_plus_{k}': m2[k] for k in m2}); res.update({f'dR2_{k}': m2[k]-m1[k] for k in m1})
    rng = np.random.default_rng(seed); B = rng.integers(0, n, (n_boot, n)); bs = {k: [] for k in m1}
    for q in B:
        u, v = r2(a[q]), r2(b[q]); [bs[k].append(v[k]-u[k]) for k in bs]
    for k in bs: res[f'dR2_{k}_lo'], res[f'dR2_{k}_hi'] = np.percentile(bs[k], [2.5, 97.5]).tolist()
    if n_perm:
        u, ax, ex = additive(add); q = [additive(f) for f in base]; Zp = np.column_stack([np.ones(n), AS, *([EP] if EP is not None else []), *[z_[0] for z_ in q]]); fp = Zp@np.linalg.lstsq(Zp, u, rcond=None)[0]; Ze = np.stack([z_[2].ravel() for z_ in q], 1); fe = (Ze@np.linalg.lstsq(Ze, ex.ravel(), rcond=None)[0]).reshape(ex.shape); rp, re_ = u-fp, ex-fe; ref = {k: np.mean([r2(O2[r])[k]-r2(O1[r])[k] for r in range(perm_reps)]) for k in m1}; cnt = {k: 0 for k in m1}; b1 = [r2(O1[r]) for r in range(perm_reps)]
        for _ in range(n_perm):
            s = rng.permutation(n); xx = ax+(fp+rp[s])[:, None]+fe+re_[s]; d = [r2(cv(Y, base+[xx], AS, FF[r], EP)) for r in range(perm_reps)]
            for k in cnt: cnt[k] += np.mean([d[r][k]-b1[r][k] for r in range(perm_reps)]) >= ref[k]-1e-15
        for k in cnt: res[f'p_{k}'] = (1+cnt[k])/(1+n_perm)
    res['n'] = n; return res
