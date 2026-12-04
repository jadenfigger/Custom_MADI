"""Tests for sim/waveforms.py (CPU only). Uses the stored encodings.npz when present, else rebuilds."""
import math
from pathlib import Path

import numpy as np
import pytest

from analysis.neuropil_waveform_pilot.sim import waveforms as W


@pytest.fixture(scope="module")
def enc():
    p = Path(W.OUT_DIR) / "encodings.npz"
    if p.exists():
        return W.EncodingSet.from_npz(p)
    return W.build_encoding_set()


def _gmax(m):
    return {"PGSE_Connectome": W.G_CONN, "FEXI_DDE_Clinical80": W.G_FEXI}.get(m["family"], W.G_CLIN)


def test_constants():
    assert W.GAMMA == 2.6752218744e8 and W.H_MS == 0.5 and W.N_STRIDES == 680 and W.T_MAX_MS == 340.0
    assert (W.TIMING.t_exc_dead, W.TIMING.half_gap, W.TIMING.t_epi) == (3.0, 4.0, 13.0)
    assert enc is not None


def test_shapes_unit(enc):
    assert enc.shapes.shape[1] == 680
    assert np.allclose(np.abs(enc.shapes).max(axis=1), 1.0, atol=1e-12)
    assert len({s.tobytes() for s in np.round(enc.shapes, 12)}) == len(enc.shapes)


def test_b0_once(enc):
    z = [m for m in enc.columns if m["b_nominal"] == 0]
    assert len(z) == 1 and z[0]["col"] == 0
    assert np.all(W.reconstruct_waveform(enc, 0) == 0)


def test_all_columns(enc):
    for m in enc.columns:
        c = m["col"]
        wf = W.reconstruct_waveform(enc, c)
        Bg = W.btensor_of_column(enc, c)
        Bt = Bg.sum(axis=0)
        tr = np.trace(Bt)
        if m["b_nominal"] > 0:
            assert abs(tr - m["b_nominal"]) / m["b_nominal"] < 1e-9, m["label"]
        # zero 0th moment per group
        for g in range(wf.shape[0]):
            mom = np.abs(wf[g].sum(axis=0))
            scale = np.abs(wf[g]).sum() + 1e-300
            assert mom.max() / scale < 1e-12, m["label"]
        # limits
        gn = np.linalg.norm(wf, axis=2).max()
        assert gn <= _gmax(m) * (1 + 1e-9), m["label"]
        if m["family"] != "PGSE_Connectome":
            for g in range(wf.shape[0]):
                gp = np.pad(wf[g], ((1, 1), (0, 0)))
                assert np.abs(np.diff(gp, axis=0)).max() <= W.JUMP_CLIN * (1 + 1e-9), m["label"]
        # total within 320 ms
        nz = np.nonzero(np.abs(wf).sum(axis=(0, 2)))[0]
        if len(nz):
            assert (nz[-1] + 1) * W.H_MS <= W.T_MAX_MS + 1e-9, m["label"]
        # eigenvalues
        ev = np.sort(np.linalg.eigvalsh(Bt))[::-1]
        if m.get("shape_type") == "LTE":
            assert abs(ev[0] - m["b_nominal"]) / m["b_nominal"] < 1e-6 and ev[1:].max() < 1e-6 * m["b_nominal"]
        if m.get("shape_type") == "STE":
            assert np.abs(ev - m["b_nominal"] / 3).max() / (m["b_nominal"] / 3) < 1e-6, (m["label"], ev)


def test_ste_within_windows(enc):
    for m in enc.columns:
        if m.get("shape_type") != "STE":
            continue
        wf = W.reconstruct_waveform(enc, m["col"])[0]
        (a1, e1), (a2, e2) = W._ste_windows(m["TE"])
        sh = int(round((W.START_MS / W.H_MS))) - a1  # sim = scanner + shift
        nz = np.nonzero(np.abs(wf).sum(axis=1))[0]
        assert nz.min() >= a1 + sh and nz.max() < e2 + sh
        gap = np.arange(e1 + sh, a2 + sh)
        assert np.abs(wf[gap]).max() == 0


def test_ste_bmax_and_dropped(enc):
    info = enc.info["btensor"]
    assert info["TE88"]["b_max_STE"] > 400 and info["TE104"]["b_max_STE"] > 400
    for m in enc.columns:
        if m.get("shape_type") == "STE":
            assert m["b_nominal"] <= m["b_max_STE"] * (1 + 1e-12)
    for m in enc.infeasible:
        if m.get("shape_type") == "STE":
            assert m["b_nominal"] > m["b_max_STE"]


def test_fexi(enc):
    ch = enc.info["fexi_search"]["choice"]
    assert ch["G2000_mT"] <= 76.0
    for m in enc.columns:
        if m["family"] != "FEXI_DDE_Clinical80":
            continue
        wf = W.reconstruct_waveform(enc, m["col"])
        if m["b_f"] == 0:
            assert wf.shape[0] == 1 and m["config"] == "readout_only"
            continue
        assert wf.shape[0] == 2
        nz0 = np.nonzero(np.abs(wf[0]).sum(axis=1))[0]
        nz1 = np.nonzero(np.abs(wf[1]).sum(axis=1))[0]
        assert nz1.min() > nz0.max()
        assert (nz1.min() - nz0.max() - 1) * W.H_MS == pytest.approx(m["t_m"])
        assert nz0.min() * W.H_MS == pytest.approx(W.START_MS)
        n1 = enc.term_n[m["col"], 0, 0]
        n2 = enc.term_n[m["col"], 1, 0]
        assert (n1 @ n2 == 1.0) == (m["config"] == "par") and (n1 @ n2 == 0.0) == (m["config"] == "orth")
    # no duplicate b_f=0 columns
    labs = [m["label"] for m in enc.columns if m["family"] == "FEXI_DDE_Clinical80" and m["b_f"] == 0]
    assert len(labs) == len(set(labs)) == 4
    for m in enc.infeasible:
        if m["family"] == "FEXI_DDE_Clinical80":
            assert m.get("reason")


def test_connectome_flags(enc):
    a8 = [m for m in enc.columns + enc.infeasible if m.get("cdmd_a8_shell")]
    assert len(a8) == 9
    for m in enc.infeasible:
        assert m.get("reason")


def test_pgse_te_table(enc):
    t = {(r["delta"], r["Delta"]): r["TE_min"] for r in enc.info["pgse_clinical80_te_table"]}
    assert t[(18.0, 28.0)] == 71.0 and t[(24.0, 65.0)] == 105.5
    te, s = W.min_te(18.0, 28.0)
    assert s >= 3.0 and s + 18.5 <= te / 2 - 4 and s + 28 >= te / 2 + 4 and s + 28 + 18.5 <= te - 13


def test_free_water_analytic(enc):
    """Gaussian signal from cell waveform (independent Simpson per cell) = exp(-b_total D)."""
    D = 3.0e-9  # m^2/s
    for m in enc.columns:
        c = m["col"]
        wf = W.reconstruct_waveform(enc, c)
        sig = 1.0
        for g in range(wf.shape[0]):
            gg = wf[g]
            q0 = np.vstack([np.zeros(3), W.GAMMA * W.H_S * np.cumsum(gg, axis=0)])
            a, b_ = q0[:-1], q0[1:]
            mid = 0.5 * (a + b_)
            integ = (W.H_S / 6.0) * ((a ** 2).sum(1) + 4 * (mid ** 2).sum(1) + (b_ ** 2).sum(1)).sum()
            sig *= math.exp(-D * W.GAMMA ** 0 * integ)  # q already contains GAMMA
        bt = m["b_total"] * 1e6
        assert sig == pytest.approx(math.exp(-bt * D), rel=1e-9, abs=1e-300), m["label"]
        assert m["b_total"] == pytest.approx(m["b_nominal"], rel=1e-9, abs=1e-12)


def test_roundtrip_npz(enc, tmp_path):
    p = tmp_path / "e.npz"
    enc.to_npz(p)
    e2 = W.EncodingSet.from_npz(p)
    assert np.array_equal(e2.shapes, enc.shapes) and np.array_equal(e2.term_G, enc.term_G)
    assert len(e2.columns) == len(enc.columns)
