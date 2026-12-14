import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import verify_block1_repeat as verify
from design import C, cases, geometries


def test_cap(monkeypatch):
    assert len(cases()) == 18
    monkeypatch.setitem(C, "rates", [60,65,70,75])
    with pytest.raises(ValueError):
        cases()


def test_steps():
    assert run.configuration(.0005, True).n_steps == 1
    assert [run.configuration(t).n_steps for t in C["steps_ms"]] == [57000,114000]


def test_calibration():
    for rho, vol, _, pp in geometries().values():
        av, _ = governing(rho, vol)
        for _, rate, dt in cases():
            assert abs(run.w.kio_to_pp(rate, av, run.configuration(dt))-pp*rate/60*np.sqrt(dt/.001)) < 1e-12


def governing(rho, vol):
    from madi.ensemble import governing_mean_A_over_V
    return governing_mean_A_over_V(rho*vol*1e-6, rho, run.configuration(.001))


def test_crossing_and_seal():
    b = np.array([True, True, True, False])
    m = run.w._membrane_transition_counts(np.zeros(4), b, np.array([0,1,1,0]), np.array([True,True,False,True]))
    assert list(m) == [0,2,1,1]
    assert list(0**m) == [1,0,0,0]


def test_stationary_and_free():
    y = np.broadcast_to(np.arange(58)[None,:,None], (2,58,3)).copy().astype(float)
    np.testing.assert_array_equal(verify.signals(y), np.ones(9))
    # Integrated Brownian motion covariance, exact rectangular-lobe quadrature.
    t = np.arange(58)
    a, b = np.minimum.outer(t,t), np.maximum.outer(t,t)
    cov = 3*a**2*(b-a/3)
    for D, shell in zip(C["Delta"], C["b"]):
        v = np.zeros(58)
        v[[8,D,D+8]] = [-1,-1,1]
        variance = v@cov@v * .001*shell/(64*(D-8/3))
        assert np.exp(-variance/2) == pytest.approx(np.exp(-.003*shell), abs=1e-14)


def test_fresh_seeds():
    import json
    old = json.loads((Path(__file__).resolve().parents[2] / "2026-12-14_refusal_block1/config/design.json").read_text())
    for key in ("layout_base", "walk_base"):
        mine = {C[key] + n for n in C["nodes"]}
        prior = {old[k] + n for n in old["nodes"] for k in ("layout_base", "walk_base")}
        assert not mine & prior
    for key in ("nodes", "rates", "steps_ms", "walkers", "cap", "Delta", "b",
                "packing_gap", "occupancy_drift", "signal_gap"):
        assert C[key] == old[key]
