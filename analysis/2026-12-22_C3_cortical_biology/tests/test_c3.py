import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from engine import *
def fake(parc="DKT", n=7, noise=.5, f=lambda d: rk(d.t1wt2w), conv=False):
    d = refs(parc); g = np.random.default_rng(0); out = []
    for i in range(n):
        q = d[["hemi", "region"]].copy(); q["participant"] = i; q["timing"] = f(d) + noise * g.normal(size=len(d))
        if conv: q["conv_md"] = g.normal(size=len(d))
        out.append(q)
    return pd.concat(out)
def test_barycentric_reproduces_linear_field_and_rejects_masked():
    v = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1.]]); t = np.array([[0,1,2],[1,3,2],[3,4,2],[4,0,2],[1,0,5],[3,1,5],[4,3,5],[0,4,5]])
    bw = bary_weights(v, t, np.array([[1, 1, 1.], [1, 0, 0]]), k=8); y = resample(np.arange(6.), bw); assert np.allclose(y, [1, 0])
    ok = np.ones(6, bool); ok[2] = False; y = resample(np.arange(6.), bw, ok); assert np.isnan(y[0]) and y[1] == 0
def test_parcel_counts_and_lobes():
    for p, n in (("DK", 68), ("DKT", 62)): d = refs(p); assert len(d) == n and d[MAPS + GEOM].notna().all().all() and (d.groupby("region").size() == 2).all()
    assert not set(refs("DKT").region) & {"bankssts", "frontalpole", "temporalpole"}
def test_spin_is_within_hemisphere_permutation():
    d = refs("DK"); h = d.hemi.to_numpy(); P = spin_perms(d[["sph_x", "sph_y", "sph_z"]].to_numpy(), h, 50, 0)
    assert all(sorted(p) == list(range(68)) for p in P) and (h[P] == h).all()
def test_moran_null_preserves_moments():
    d = refs("DK"); V = moran_basis(d[["mid_x", "mid_y", "mid_z"]].to_numpy(), d.hemi.to_numpy()); assert V.shape == (68, 67)
    x = rk(d.t1wt2w); N = moran_null(x, V, 20, np.random.default_rng(0)); assert np.allclose(N.mean(1), 0) and np.allclose(N.std(1), 1)
def test_staining_direction():  # layer I (cell-poor) must be palest = highest raw value
    import json; q = json.loads((STUDY / "derived/mapping_qc.json").read_text()); assert all(np.argmax(q[f"{h}_depth_profile_mean_every5"]) == 0 for h in "LR")
def test_recovers_planted_myelin_and_not_noise():
    t = analyse(fake(conv=True), "DKT", 1000, 200); v = verdict(t, "geom"); assert v["H2"]; assert set(t.adjust) == {"raw", "geom", "geom+conv"}
    n = analyse(fake(f=lambda d: 0 * d.t1wt2w, noise=1), "DKT", 1000, 200); assert not any(verdict(n, "geom").values())
    assert (dominance(fake(), "DKT").loc["t1wt2w"].drop("t1wt2w") > .95).all()
def test_missing_parcel_and_contrasts():
    f = fake(); f = f[~((f.region == "insula") & (f.participant == 3))]; r, Y, _ = prep(f, "DKT"); assert len(r) == 60 and Y.shape == (7, 60)
    c = contrasts(fake(), "DKT").set_index("contrast"); assert c.loc["A1-M1", "mean"] > 0 and c.p_flip.min() >= 2 / 128 - 1e-9
