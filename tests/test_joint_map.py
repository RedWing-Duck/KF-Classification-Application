"""Tests for the joint-map exploration (applications/joint_map.py).

EXPLORATION code: the maps are bookkeeping over the existing scalar
families, so the witnesses are *internal* -- the 2D machinery must
agree, cell by cell and slice by slice, with the 1D scalar machinery
it is built from, and with the handful of thesis values that fall
inside the maps.  Nothing here tests a two-parameter claim, because
the thesis makes none.

Witnesses used:

* Slice consistency: every cell of each map is recomputed directly
  from the 1D constructor (an independent path through the test,
  which catches axis transposition and indexing errors in the grid
  builder), and the relay surface's column boundaries are recomputed
  through ``analyse``/``classify`` on the 1D gain sweep.
* Thesis values inside the maps: the section 1.2 precision window
  (Pi0 = 1, c = 1, R2 = 0.05 gives the window (1/9, 4) in Pi), and
  Proposition 5.13's mixed cell (Hill precision, n = 2, Pi0 = 20,
  c = 1, R2 = 0.0099 gives the mixed class (1, 0, 1)).
* The optimal envelope: sigma_*^2(Pi) against the closed form of
  Proposition 3.5, 2 Sig / (lam + sqrt(lam^2 + 2 Sig Pi)).
* The ordering probe: the three families of Proposition 7.7 must
  behave as sections 7.1-7.2 predict (see the module docstring of
  ``ordering_probe`` for the exact, limited claim).
"""

import numpy as np
import pytest

from applications.joint_map import (
    CODE_OTHER,
    CODE_WINDOW,
    class_grid,
    hill_precision_map,
    optimal_envelope,
    ordering_probe,
    precision_map,
    relay_column_edges,
    relay_surface,
)
from kfclass.core import (
    LAM,
    SIG,
    analyse,
    classify,
    g_star,
    gain_sweep,
    hill_precision_sweep,
    name,
    precision_sweep,
    prior_sweep,
    sigma2,
)


def _direct(build, u, v, R2):
    f, df = build(float(u), float(v))
    return classify(analyse(f, df), R2)["class"]


def _assert_map_matches_direct(m, build):
    for j, vv in enumerate(m["v"]):
        for i, uu in enumerate(m["u"]):
            cls = _direct(build, uu, vv, m["R2"])
            assert name(cls) == m["names"][j, i]
            if cls == "All":
                assert m["is_all"][j, i]
            else:
                assert (m["ell"][j, i], m["up"][j, i], m["k"][j, i]) == cls


# ------------------------------------------------------------- class_grid

def test_class_grid_generic_with_prior_sweep():
    m = class_grid(lambda Pi, c: prior_sweep(Pi, c),
                   [1.0, 60.0, 500.0], [0.5, 1.0], 0.008610330811826106)
    assert m["code"].shape == (2, 3)
    assert set(np.unique(m["code"])).issubset(set(range(7)))
    _assert_map_matches_direct(m, lambda Pi, c: prior_sweep(Pi, c))
    # The Prop 4.3 P2 row lives in this grid: Pi = 60, c = 1 is two rays.
    j = list(m["v"]).index(1.0)
    i = list(m["u"]).index(60.0)
    assert m["names"][j, i] == "two rays"


def test_precision_map_slice_consistency():
    m = precision_map(R2=0.0105,
                      Pi0_values=[0.5, 1.0, 5.0, 20.0, 100.0],
                      c_values=[0.2, 1.0, 5.0])
    _assert_map_matches_direct(m, lambda Pi0, c: precision_sweep(Pi0, c))


def test_precision_map_thesis_witness():
    # Thesis section 1.2: Pi0 = 1, c = 1, R2 = 0.05 -> window (1/9, 4).
    m = precision_map(R2=0.05, Pi0_values=[0.5, 1.0, 2.0],
                      c_values=[0.5, 1.0, 2.0])
    j = list(m["v"]).index(1.0)
    i = list(m["u"]).index(1.0)
    assert m["code"][j, i] == CODE_WINDOW
    f, df = precision_sweep(1.0, 1.0)
    C = classify(analyse(f, df), 0.05)
    (lo, hi), = C["components"]
    assert lo == pytest.approx(np.log10(1.0 / 9.0), abs=1e-9)
    assert hi == pytest.approx(np.log10(4.0), abs=1e-9)


def test_hill_precision_map_slice_consistency_and_witness():
    m = hill_precision_map(2, R2=0.0099,
                           Pi0_values=[10.0, 20.0, 28.0, 50.0],
                           c_values=[0.5, 1.0, 2.0])
    _assert_map_matches_direct(
        m, lambda Pi0, c: hill_precision_sweep(Pi0, 2, c))
    # Proposition 5.13's mixed cell, inside the map.
    j = list(m["v"]).index(1.0)
    i = list(m["u"]).index(20.0)
    assert (m["ell"][j, i], m["up"][j, i], m["k"][j, i]) == (1, 0, 1)
    assert m["code"][j, i] == CODE_OTHER


# ---------------------------------------------------------- relay surface

def test_relay_surface_values_and_mask():
    s = relay_surface(0.0075, G_values=[0.1, 1.0, 10.0],
                      Pi_values=[0.5, 100.0])
    want = sigma2(np.array([0.1, 1.0, 10.0])[None, :],
                  np.array([0.5, 100.0])[:, None])
    assert np.allclose(s["values"], want, rtol=0, atol=0)
    assert (s["fail"] == (want > 0.0075)).all()


@pytest.mark.parametrize("Pi,R2", [(1.0, 0.0075), (100.0, 0.0075),
                                   (1000.0, 0.0075), (100.0, 0.0099)])
def test_relay_column_edges_match_gain_sweep(Pi, R2):
    edges = relay_column_edges(Pi, R2)
    f, df = gain_sweep(lambda th: th, lambda th: 1.0 + 0.0 * th, Pi)
    C = classify(analyse(f, df), R2)
    interior = sorted(x for comp in C["components"] for x in comp
                      if abs(x) < 200)
    assert len(edges) == len(interior)
    for e, c in zip(edges, interior):
        assert e == pytest.approx(c, abs=1e-4)


def test_optimal_envelope_matches_closed_form():
    Pis = np.logspace(-2, 4, 25)
    env = optimal_envelope(Pis)
    closed = 2 * SIG / (LAM + np.sqrt(LAM ** 2 + 2 * SIG * Pis))
    assert np.allclose(env["sigma_star2"], closed, rtol=1e-12, atol=1e-15)
    # The envelope points lie on the surface: sigma2(G*(Pi), Pi).
    on_surface = sigma2(env["G_star"], Pis)
    assert np.allclose(on_surface, env["sigma_star2"], rtol=1e-12, atol=1e-15)
    assert np.allclose(env["G_star"], g_star(Pis), rtol=0, atol=0)
    # And no other gain does better at the same Pi (sampled check).
    for Pi, ss in zip(Pis[::8], env["sigma_star2"][::8]):
        Gs = np.logspace(-4, 4, 161)
        assert sigma2(Gs, Pi).min() >= ss - 1e-12


# ---------------------------------------------------------- ordering probe

def test_ordering_probe_all_consistent():
    probe = ordering_probe()
    for fam, r in probe.items():
        assert r["consistent"], fam


def test_ordering_probe_ordered_families_are_monotone():
    probe = ordering_probe()
    for fam in ("precision", "matched_power"):
        errs = probe[fam]["errors"]
        assert probe[fam]["ordered_per_thesis"]
        assert np.all(np.diff(errs) <= 1e-9 * np.maximum(1.0, errs[:-1]))
    # Matched power starts at P(0+) = sigma_*^2(1) (thesis 6.1).
    mp = probe["matched_power"]
    assert mp["errors"][0] == pytest.approx(0.0099505, abs=2e-7)
    assert mp["errors"][-1] < mp["errors"][0]


def test_ordering_probe_matched_variance_negative_control():
    probe = ordering_probe()
    mv = probe["matched_variance"]
    assert not mv["ordered_per_thesis"]
    assert not mv["monotone_nonincreasing"]
    assert mv["hump"]
    # The hump is the section 6.2 peak: Pmax = 0.008333 at tau = 1
    # for Sig = 0.01, v = 0.05.
    assert mv["errors"].max() == pytest.approx(0.0083333, abs=1e-6)
    tau_at_max = mv["values"][int(np.argmax(mv["errors"]))]
    assert tau_at_max == pytest.approx(1.0, abs=0.15)
