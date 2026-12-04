import numpy as np

from analysis.neuropil_waveform_pilot.sim import manifest as mf


def test_point_count_and_unique_ids():
    m = mf.build_manifest()
    ids = m["point_id"]
    assert len(ids) == 1088
    assert len(np.unique(ids)) == 1088
    assert ids.min() == 0 and ids.max() == 1087
    assert np.array_equal(ids, np.arange(1088))


def test_benchmarks_are_64_and_labelled():
    m = mf.build_manifest()
    bench_mask = np.array([k == "benchmark" for k in m["kind"]])
    assert bench_mask.sum() == 64
    assert np.all(np.where(bench_mask)[0] >= 1024)
    assert np.all(np.array(m["kind"][:1024]) == "sobol")


def test_sobol_ranges_respected():
    m = mf.build_manifest()
    th = m["theta"][:1024]
    for j, name in enumerate(mf.PARAM_NAMES):
        lo, hi = mf.RANGES[name]
        assert th[:, j].min() >= lo, name
        assert th[:, j].max() <= hi, name


def test_benchmarks_inside_ranges_except_free_water():
    m = mf.build_manifest()
    for i in range(1024, 1088):
        if m["label"][i] == "free_water":
            continue
        for j, name in enumerate(mf.PARAM_NAMES):
            lo, hi = mf.RANGES[name]
            assert lo <= m["theta"][i, j] <= hi, (i, name)


def test_shards_partition_all_ids():
    seen = []
    for k in range(mf.N_SHARDS):
        pts = mf.shard_points(k)
        assert len(pts) == 68
        seen.extend(pts.tolist())
    assert sorted(seen) == list(range(1088))


def test_determinism():
    a = mf.build_manifest()
    b = mf.build_manifest()
    assert np.array_equal(a["theta"], b["theta"])
    assert a["x3d"] == b["x3d"]
    assert mf.manifest_csv_text(a) == mf.manifest_csv_text(b)


def test_x3d_constraints_and_count():
    m = mf.build_manifest()
    x3d = m["x3d"]
    assert len(x3d) == 16
    assert [r["x3d_id"] for r in x3d] == list(range(16))
    assert [r["shard"] for r in x3d] == list(range(16))
    assert len({r["source_point_id"] for r in x3d}) == 16
    for r in x3d:
        v, phi = r["theta"][0], r["theta"][1]
        assert v <= 0.72
        assert v * phi <= 0.30
        # the stored theta must match the source point
        assert np.allclose(m["theta"][r["source_point_id"]], r["theta"])


def test_k_ne_over_k_se_ratio():
    m = mf.build_manifest()
    checked = 0
    for i in range(1088):
        kappa = m["theta"][i, 3]
        if kappa <= 0:
            continue
        r_s = m["theta"][i, 2]
        ratio = m["derived"]["k_ne_per_s"][i] / m["derived"]["k_se_per_s"][i]
        assert np.isclose(ratio, (2 / 0.5) / (3 / r_s), rtol=1e-12)
        checked += 1
    assert checked > 1000


def test_derived_formulas_spot_check():
    d = mf.derived((0.70, 0.25, 6.0, 0.020, 2.0))
    assert np.isclose(d["f_s"], 0.175)
    assert np.isclose(d["f_n"], 0.525)
    assert np.isclose(d["f_e"], 0.30)
    assert np.isclose(d["D_e"], 3.0 / (1 + 0.8 * 0.70))
    assert np.isclose(d["k_se_per_s"], 1000 * 0.020 * 3 / 6.0)
    assert np.isclose(d["k_ne_per_s"], 1000 * 0.020 * 2 / 0.5)
