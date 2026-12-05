"""Tests for the correlated-noise application (thesis section 6).

Oracles are the thesis's own recorded worked values -- the same values
plotted in the thesis figure on the author's personal site:
  6.2 (lam = Sig = v = 1): Pmax = 0.50 at tau = 1; window at R2 = 0.40
      is ~(0.146, 6.85) with tau_- * tau_+ = 1/lam^2 = 1.
  6.1 (lam = 1, Sig = 0.01, Pi = 1): P(1) = 0.0098039, P(10) = 0.0067813,
      P strictly decreasing, failure set a lower ray.
"""

import numpy as np

from applications.correlated_noise import (
    lower_ray_edge_matched_power,
    p_matched_power,
    p_matched_variance,
    window_matched_variance,
)


def test_matched_variance_peak():
    assert abs(float(p_matched_variance(1.0)) - 0.50) < 1e-12


def test_matched_variance_log_symmetry():
    # A(tau) = A(1/(lam^2 tau)) at lam = 1, so P(tau) = P(1/tau).
    for tau in (0.05, 0.2, 0.7, 3.0, 20.0):
        assert abs(float(p_matched_variance(tau)) - float(p_matched_variance(1.0 / tau))) < 1e-12


def test_matched_variance_window():
    win = window_matched_variance(0.40)
    assert win is not None
    tau_minus, tau_plus = win
    assert abs(tau_minus - 0.146) < 1e-3
    assert abs(tau_plus - 6.85) < 1e-2
    assert abs(tau_minus * tau_plus - 1.0) < 1e-8
    # The window edges are exactly where P crosses the tolerance.
    assert abs(float(p_matched_variance(tau_minus)) - 0.40) < 1e-9
    assert abs(float(p_matched_variance(tau_plus)) - 0.40) < 1e-7


def test_matched_variance_window_extreme_tolerance():
    # Regression test (outside review, 2026-12-05): at R2 = 1e-7 the
    # window edges sit near 2.5e-15 and 4.0e14, far outside any fixed
    # bracketed search range. The closed-form edges must still find
    # them, and P must equal the tolerance at both.
    win = window_matched_variance(1e-7)
    assert win is not None
    tau_minus, tau_plus = win
    assert abs(tau_minus / 2.5e-15 - 1.0) < 1e-5
    assert abs(tau_plus / 4.0e14 - 1.0) < 1e-5
    assert abs(tau_minus * tau_plus - 1.0) < 1e-12
    assert abs(float(p_matched_variance(tau_minus)) - 1e-7) < 1e-12
    assert abs(float(p_matched_variance(tau_plus)) - 1e-7) < 1e-12


def test_matched_variance_no_window_above_peak():
    assert window_matched_variance(0.60) is None
    assert window_matched_variance(0.50) is None


def test_matched_power_worked_values():
    assert abs(float(p_matched_power(1.0)) - 0.0098039) < 5e-8
    assert abs(float(p_matched_power(10.0)) - 0.0067813) < 5e-8


def test_matched_power_strictly_decreasing():
    taus = np.logspace(-2, 3, 200)
    vals = p_matched_power(taus)
    assert np.all(np.diff(vals) < 0)


def test_matched_power_lower_ray():
    edge = lower_ray_edge_matched_power(0.0075)
    assert edge is not None and 7.0 < edge < 8.5
    assert abs(float(p_matched_power(edge)) - 0.0075) < 1e-9
    # Above the curve's starting limit there is nothing to fail.
    assert lower_ray_edge_matched_power(0.02) is None
