"""Tests for the Crouse (2023) scale-factor audit.

The anchors are the paper's printed machinery (Sections IV-VI)
applied to its Section VII-A example (DCWNA, ``T = 1``,
``R = 400``, sinusoid ``rho = 9.8``, ``omega = 1``, 200 steps):
the asymptotic constant-acceleration cost with minimum about
291.26 at ``q`` about 346.2, the trajectory-peak cost with
minimum about 256.19 at ``q`` about 70.6, the failure-set shapes
at tolerances 300 / 350 / 400 / 800, and the qualitative Fig. 2b
ordering (Crouse's gains at or below the connecting-the-dots
line, Sudano's gain above it).  The paper publishes no numeric
gain values for the 1D example, so no test here pretends to
reproduce one.
"""

import numpy as np
import pytest

from audits.crouse2023 import (
    PUBLISHED, asymptotic_mse, asymptotic_mse_iterated,
    curve_minimum, failure_set, steady_state_gain,
    sudano_candidate_roots, sudano_gain, tracking_index_gain,
    tracking_index_trajectory, trajectory_mse_curve,
    trajectory_peak_cost,
)


def test_gain_is_alpha_beta_form():
    # Steady-state gains are sane alpha-beta gains: alpha in
    # (0, 1), beta component positive and moderate.
    for q in [0.5, 10.0, 346.2, 1e5]:
        W = steady_state_gain(q)
        assert 0.0 < W[0] < 1.0
        assert 0.0 < W[1] < 2.0


def test_two_route_agreement():
    # Sylvester route vs iterated recursions (20) + (26).
    for q in [10.0, 100.0, 1000.0]:
        v1 = asymptotic_mse(q)
        v2 = asymptotic_mse_iterated(q)
        assert v1 == pytest.approx(v2, rel=1e-9)


def test_asymptotic_minimum():
    q_star, m_star = curve_minimum(asymptotic_mse)
    assert m_star == pytest.approx(291.2611, abs=1e-3)
    assert q_star == pytest.approx(346.2022, rel=1e-3)


def test_asymptotic_limits():
    # q -> 0: bias-dominated blow-up.  q -> infinity: the cost
    # approaches R = 400 from below.
    assert asymptotic_mse(1e-9) > 1e6
    m6, m9 = asymptotic_mse(1e6), asymptotic_mse(1e9)
    assert m6 < m9 < PUBLISHED["R"]
    assert PUBLISHED["R"] - m9 < 0.01


def test_asymptotic_failure_sets():
    fs = failure_set(asymptotic_mse, 800.0)
    assert fs["shape"] == "lower ray"
    assert fs["edges"] == pytest.approx([29.3550], rel=1e-3)
    fs = failure_set(asymptotic_mse, 400.0)
    assert fs["shape"] == "lower ray"
    assert fs["edges"] == pytest.approx([77.7846], rel=1e-3)
    fs = failure_set(asymptotic_mse, 350.0)
    assert fs["shape"] == "two rays"
    assert fs["edges"] == pytest.approx([105.6737, 4318.8883],
                                        rel=1e-3)
    assert fs["pass_window"] == fs["edges"]
    fs = failure_set(asymptotic_mse, 300.0)
    assert fs["shape"] == "two rays"
    assert fs["edges"] == pytest.approx([202.7180, 694.3120],
                                        rel=1e-3)


def test_trajectory_minimum_and_failure_sets():
    q_star, m_star = curve_minimum(trajectory_peak_cost)
    assert m_star == pytest.approx(256.1944, abs=1e-3)
    assert q_star == pytest.approx(70.5636, rel=1e-3)
    fs = failure_set(trajectory_peak_cost, 400.0)
    assert fs["shape"] == "lower ray"
    assert fs["edges"] == pytest.approx([8.1005], rel=1e-3)
    fs = failure_set(trajectory_peak_cost, 300.0)
    assert fs["shape"] == "two rays"
    assert fs["edges"] == pytest.approx([23.7920, 793.5231],
                                        rel=1e-3)


def test_fig2b_ordering():
    # Crouse's min-MSE gain (asymptotic) on the trajectory beats
    # the connecting-the-dots line (RMSE 20) at every step's
    # peak; Sudano's gain is above it on average.
    _, m_star = curve_minimum(asymptotic_mse)
    q_star, _ = curve_minimum(asymptotic_mse)
    rmse = np.sqrt(trajectory_mse_curve(steady_state_gain(q_star)))
    assert rmse.max() < 20.0
    _, _, W_sud = sudano_gain()
    rmse_sud = np.sqrt(trajectory_mse_curve(W_sud))
    assert rmse_sud.mean() > 20.0
    assert rmse_sud.max() > 20.0


def test_sudano_roots():
    # Two genuine roots survive the pole filtering (a beta pole
    # near alpha = 0.0656 and a TI22 pole near alpha = 0.8714
    # are both excluded); each satisfies the tracking-index
    # equation itself.
    roots = sudano_candidate_roots()
    assert len(roots) == 2
    for alpha, beta in roots:
        # Every candidate root solves the tracking-index
        # equation and has a positive, moderate beta.
        assert tracking_index_gain(alpha) == pytest.approx(
            tracking_index_trajectory(), rel=1e-9)
        assert 0.0 < beta < 2.0
    alpha, beta, _ = sudano_gain()
    assert alpha == pytest.approx(0.3059, abs=1e-3)
    assert beta == pytest.approx(0.5006, abs=1e-3)


def test_validation():
    with pytest.raises(ValueError):
        steady_state_gain(0.0)
    with pytest.raises(ValueError):
        steady_state_gain(-3.0)
    with pytest.raises(ValueError):
        trajectory_peak_cost(float("nan"))
