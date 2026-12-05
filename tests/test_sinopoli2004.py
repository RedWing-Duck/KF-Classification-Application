"""Tests for the Sinopoli et al. (2004) scalar-case audit.

The published anchor is the Section IV critical value lam_c = 0.36
for A = -1.25, C = 1, Q = 1, R = 2.5.  Everything else is a
consistency property of the paper's own machinery (the MARE bound
and the random recursion), checked robustly: Monte Carlo assertions
use small, fast runs and only inequalities that hold with a wide
margin, because at and below the critical value the sample mean is
heavy-tailed and unstable by nature.
"""

import numpy as np
import pytest

from audits.sinopoli2004 import (
    PUBLISHED, critical_value, edge_lambda, g, h, mare_fixed_point,
    mare_step, mc_run,
)


# --- The published critical value ---------------------------------------------

def test_critical_value_matches_published():
    assert abs(critical_value() - PUBLISHED["lam_c"]) <= 1e-12
    assert abs(critical_value() - 0.36) <= 1e-12


def test_critical_value_formula():
    # 1 - 1/|a|^2, the Theorem 3 lower bound.
    assert critical_value(-1.25) == pytest.approx(1.0 - 1.0 / 1.5625)
    assert critical_value(2.0) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        critical_value(0.5)


def test_maps_are_the_papers():
    # h(x) = A^2 x + Q; g reduces the covariance (for x > 0).
    assert h(0.0) == PUBLISHED["Q"]
    assert h(2.0) == pytest.approx(1.5625 * 2.0 + 1.0)
    assert 0.0 < g(2.0) < h(2.0)
    # MARE step is the convex combination (1-lam) h + lam g.
    x, lam = 3.0, 0.4
    assert mare_step(x, lam) == pytest.approx((1 - lam) * h(x) + lam * g(x))


# --- MARE fixed points ----------------------------------------------------------

def test_mare_diverges_below_critical():
    r = mare_fixed_point(0.30)
    assert not r.converged
    assert r.exceeded_cap


def test_mare_no_fixed_point_at_critical():
    # At lam = lam_c no finite fixed point exists (it would bound
    # E[P_t], contradicting the paper's Theorem 2).  The iteration
    # neither converges nor blows up geometrically within the budget:
    # it keeps growing, slowly.
    r = mare_fixed_point(0.36, max_iter=50000)
    assert not r.converged
    assert r.value > 1e3  # still growing well past any plausible bound


@pytest.mark.parametrize("lam", [0.37, 0.40, 0.50, 0.70, 0.90, 0.99])
def test_mare_fixed_points_exist_above_critical(lam):
    r = mare_fixed_point(lam)
    assert r.converged
    assert r.residual < 1e-8
    assert r.value > 0.0


def test_mare_just_above_critical_is_large():
    assert mare_fixed_point(0.37).value > 100.0


def test_mare_decreasing_in_lam():
    lams = [0.37, 0.40, 0.50, 0.70, 0.90, 0.99]
    vals = [mare_fixed_point(l).value for l in lams]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_mare_at_full_arrival_is_dare_solution():
    # lam -> 1 limit is not used (lam < 1), but at lam = 0.99 the
    # MARE value should be close to the always-arrive DARE fixed
    # point of g alone.
    x = 0.0
    for _ in range(100000):
        y = g(x)
        if abs(y - x) <= 1e-13 * max(1.0, abs(y)):
            break
        x = y
    assert mare_fixed_point(0.99).value > y  # fewer arrivals, larger bound
    assert mare_fixed_point(0.99).value == pytest.approx(y, rel=0.05)


# --- Classification edges on the MARE curve -------------------------------------

@pytest.mark.parametrize("R2", [50.0, 200.0, 1000.0])
def test_edge_lambda_inverts_mare_curve(R2):
    lam_star = edge_lambda(R2)
    r = mare_fixed_point(lam_star)
    assert r.converged
    assert r.value == pytest.approx(R2, rel=0.005)


def test_edges_approach_critical_value():
    edges = [edge_lambda(R2) for R2 in (50.0, 200.0, 1000.0)]
    assert edges[0] > edges[1] > edges[2] > critical_value()
    # R2 = 1000 edge is within 0.002 of lam_c = 0.36.
    assert edges[2] - critical_value() < 0.002


# --- Monte Carlo ------------------------------------------------------------------

def test_mc_above_critical_settles_below_mare_bound():
    out = mc_run(0.70, T=300, ntraj=4000, seed=20241204,
                 checkpoints=(300,))
    mean = out["checkpoints"][300]["mean"]
    assert np.isfinite(mean)
    assert mean <= mare_fixed_point(0.70).value * 1.05


def test_mc_seed_stability_at_070():
    a = mc_run(0.70, T=300, ntraj=4000, seed=1, checkpoints=(300,))
    b = mc_run(0.70, T=300, ntraj=4000, seed=2, checkpoints=(300,))
    ma, mb = a["checkpoints"][300]["mean"], b["checkpoints"][300]["mean"]
    assert abs(ma - mb) <= 0.05 * max(ma, mb)


def test_mc_below_critical_is_heavy_tailed():
    # At lam = 0.30 the sample mean dwarfs the settled lam = 0.70 mean
    # and individual trajectories reach very large covariances.
    low = mc_run(0.30, T=300, ntraj=4000, seed=20241204,
                 checkpoints=(300,))
    high = mc_run(0.70, T=300, ntraj=4000, seed=20241204,
                  checkpoints=(300,))
    assert low["checkpoints"][300]["mean"] > 10.0 * \
        high["checkpoints"][300]["mean"]
    assert low["checkpoints"][300]["max"] > 1e5
