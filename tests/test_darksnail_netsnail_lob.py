"""Tests for the DarkSnail netsnail & lob-triad reciprocal audit."""

import math

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from audits.darksnail_netsnail_lob import (
    PUBLISHED,
    classify_ema_regime,
    dema_ar1_mse_dalpha,
    drop_gap_gate_table,
    dynamic_nis_threshold,
    ema_ar1_mse,
    ema_diagnostics,
    gaussian_false_pending_prob,
    hclock_clumps_to_quarantine,
    hclock_nominal_ticks_to_recover,
    netsnail_burst_horizons,
    open_loop_drop_variance_ar1,
    rewind_collapse_morse_edge,
    simulate_ema_ar1_mc,
    simulate_gated_ema_variance,
    truncated_normal_second_moment,
)


def _lyapunov_mse(alpha, phi, q, r):
    one_m_a = 1.0 - alpha
    F = np.array([
        [phi, 0.0],
        [one_m_a * (1.0 - phi), one_m_a],
    ])
    Q_mat = np.array([
        [q, -one_m_a * q],
        [-one_m_a * q, one_m_a * one_m_a * q + alpha * alpha * r],
    ])
    return float(solve_discrete_lyapunov(F, Q_mat)[1, 1])


def test_ema_diagnostics_exact():
    net = ema_diagnostics(PUBLISHED["netsnail_ema_alpha"], tick_hz=PUBLISHED["netsnail_tick_hz"])
    lob = ema_diagnostics(PUBLISHED["lob_triad_ema_alpha"])
    assert net["iid_var_ratio"] == pytest.approx(1.0 / 24.0, rel=1e-12)
    assert net["equiv_sample_window"] == pytest.approx(24.0, rel=1e-12)
    assert net["tau_ticks"] == pytest.approx(-1.0 / math.log(0.92), rel=1e-12)
    assert net["tau_seconds"] == pytest.approx(net["tau_ticks"] / 128.0, rel=1e-12)
    assert lob["iid_var_ratio"] == pytest.approx(1.0 / 39.0, rel=1e-12)
    assert lob["equiv_sample_window"] == pytest.approx(39.0, rel=1e-12)
    assert lob["tau_ticks"] == pytest.approx(-1.0 / math.log(0.95), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.08, 0.25, 0.60, 0.95])
@pytest.mark.parametrize("phi,q,r", [(0.98, 0.04, 1.0), (0.80, 0.5, 0.2), (0.0, 1.0, 2.0)])
def test_ema_ar1_mse_matches_lyapunov_to_machine_precision(alpha, phi, q, r):
    cf = float(ema_ar1_mse(alpha, phi, q, r))
    ly = _lyapunov_mse(alpha, phi, q, r)
    assert cf == pytest.approx(ly, rel=1e-12, abs=1e-13)


def test_ema_ar1_derivative_matches_finite_difference():
    phi, q, r = 0.95, 0.1, 1.0
    eps = 1e-7
    for alpha in (0.05, 0.08, 0.25, 0.7):
        fd = (float(ema_ar1_mse(alpha + eps, phi, q, r))
              - float(ema_ar1_mse(alpha - eps, phi, q, r))) / (2.0 * eps)
        an = float(dema_ar1_mse_dalpha(alpha, phi, q, r))
        assert an == pytest.approx(fd, rel=1e-6)


def test_ema_ar1_mse_matches_monte_carlo():
    phi, q, r = 0.95, 0.1, 1.0
    for alpha in (0.05, 0.08):
        cf = float(ema_ar1_mse(alpha, phi, q, r))
        mc = simulate_ema_ar1_mc(alpha, phi, q, r, steps=30000, burn=1000, seed=11)
        assert abs(mc - cf) <= 0.06 * cf


def test_kfclass_ema_gain_classification_topology():
    # At R2 = 0.35 (between MSE* ~ 0.1744 and endpoints ~ 1.0), class is two rays
    reg = classify_ema_regime(phi=0.98, q=0.04, r=1.0, R2=0.35)
    assert reg["class_name"] == "two rays"
    assert len(reg["turning_points_alpha"]) == 1
    assert reg["turning_points_alpha"][0]["kind"] == "min"
    assert reg["L_minus_alpha0"] == pytest.approx(0.04 / (1.0 - 0.98 ** 2), rel=1e-9)
    assert reg["L_plus_alpha1"] == pytest.approx(1.0, rel=1e-9)
    assert not reg["gain_evaluations"][0.05]["fails"]
    assert not reg["gain_evaluations"][0.08]["fails"]
    # Below minimum -> All; above both endpoints -> Empty
    assert classify_ema_regime(0.98, 0.04, 1.0, R2=0.10)["class_name"] == "All"
    assert classify_ema_regime(0.98, 0.04, 1.0, R2=1.50)["class_name"] == "Empty"


def test_pullback_threshold_tightens_with_gap_and_truncates_variance():
    table = drop_gap_gate_table()
    thresholds = [row["nis_threshold"] for row in table]
    # Strictly non-increasing until hitting the 0.5 * 6.5 = 3.25 floor
    assert all(a >= b for a, b in zip(thresholds, thresholds[1:]))
    assert thresholds[-1] == pytest.approx(3.25, rel=1e-12)
    assert thresholds[0] > 5.0 * thresholds[-1]
    # Truncation factor strictly less than 1 and monotonically decreasing as T shrinks
    truncs = [row["single_step_var_truncation"] for row in table]
    assert all(0.0 < t < 1.0 for t in truncs)
    assert all(a >= b for a, b in zip(truncs, truncs[1:]))
    # Live gated EMA shows stronger shrinkage at smaller threshold
    sim_hi = simulate_gated_ema_variance(0.08, dynamic_nis_threshold(1 / 128.0, 6.5), steps=12000, burn=1000, seed=5)
    sim_lo = simulate_gated_ema_variance(0.05, dynamic_nis_threshold(0.8, 10.828), steps=12000, burn=1000, seed=5)
    assert sim_lo["mean_var_measured"] < sim_hi["mean_var_measured"]
    assert sim_lo["mean_var_measured"] < 0.85


def test_hclock_and_burst_horizons_exact():
    hc = hclock_clumps_to_quarantine(0.0)
    assert hc["clumps_to_quarantine"] == 3   # 2*1.15 = 2.30 < 2.5 <= 3.45
    assert hc["jumps_to_quarantine"] == 2    # 1*1.85 = 1.85 < 2.5 <= 3.70
    # 2.5 * 0.88^7 = 1.0216 >= 1.0; 2.5 * 0.88^8 = 0.8990 < 1.0
    assert hclock_nominal_ticks_to_recover(2.5) == 8
    assert hclock_nominal_ticks_to_recover(0.5) == 0
    assert rewind_collapse_morse_edge(12) == pytest.approx(64.0)
    horizons = netsnail_burst_horizons(eps=0.05)
    assert [h["k_ticks"] for h in horizons] == [10, 32, 64]
    for h in horizons:
        assert (1.0 - h["gamma_min_iid"]) ** h["k_ticks"] == pytest.approx(0.05, rel=1e-12)


def test_open_loop_drop_variance_ar1():
    # Random walk (phi=1): linear growth p0 + k*q
    assert open_loop_drop_variance_ar1(0.5, 10, 1.0, 0.2) == pytest.approx(2.5, rel=1e-12)
    # Stable AR(1): matches direct recursion
    p = 0.2
    for k in range(1, 8):
        p = (0.9 ** 2) * p + 0.1
        assert open_loop_drop_variance_ar1(0.2, k, 0.9, 0.1) == pytest.approx(p, rel=1e-12)
    assert gaussian_false_pending_prob(17.29) < 1e-4
    assert truncated_normal_second_moment(3.25) == pytest.approx(0.6950, abs=1e-3)
