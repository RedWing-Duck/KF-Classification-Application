"""Tests for the Mo & Sinopoli (2008) Section V counterexample harness.

The decisive assertions are the deterministic MARE ones (no sampling
noise): the counterexample system has no MARE fixed point at
p = 0.80, 0.85, 0.90 -- where the naive critical-value formula 3/4
says it should be safe -- while the C = I control converges there;
both converge at 0.96 and 0.99; neither converges at its published
critical value.  The Monte Carlo assertions use small, fast runs
and only the robust contrast (a large late-window ratio at
p = 0.85, stability at p = 0.99).
"""

import numpy as np
import pytest

from audits.mo_sinopoli2008 import (
    A, C_CONTROL, C_COUNTEREXAMPLE, PUBLISHED, g_mat, h_mat,
    mare_fixed_point_mat, mc_probe,
)


def test_published_values():
    assert PUBLISHED["pc_counterexample"] == pytest.approx(15.0 / 16.0)
    assert PUBLISHED["pc_naive"] == pytest.approx(1.0 - 1.0 / 4.0)
    assert set(np.linalg.eigvals(A)) == {-2.0, 2.0}
    assert np.linalg.matrix_rank(C_COUNTEREXAMPLE) == 1


def test_maps_reduce_covariance_on_arrival():
    X = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert np.trace(g_mat(X, C_CONTROL)) < np.trace(h_mat(X))
    assert np.trace(g_mat(X, C_COUNTEREXAMPLE)) < np.trace(h_mat(X))
    # h for A = diag(2, -2), Q = I:
    H = h_mat(np.eye(2))
    assert H == pytest.approx(np.diag([5.0, 5.0]))


# --- MARE: the deterministic line of evidence -----------------------------------

@pytest.mark.parametrize("p", [0.80, 0.85, 0.90])
def test_mare_counterexample_diverges_where_naive_formula_says_safe(p):
    r = mare_fixed_point_mat(C_COUNTEREXAMPLE, p)
    assert not r.converged


@pytest.mark.parametrize("p", [0.80, 0.85, 0.90])
def test_mare_control_converges_at_same_rates(p):
    r = mare_fixed_point_mat(C_CONTROL, p)
    assert r.converged
    assert np.isfinite(r.trace)


@pytest.mark.parametrize("p", [0.96, 0.99])
def test_mare_both_converge_above_counterexample_pc(p):
    assert mare_fixed_point_mat(C_COUNTEREXAMPLE, p).converged
    assert mare_fixed_point_mat(C_CONTROL, p).converged


def test_mare_no_fixed_point_at_published_critical_values():
    assert not mare_fixed_point_mat(
        C_COUNTEREXAMPLE, PUBLISHED["pc_counterexample"]).converged
    assert not mare_fixed_point_mat(
        C_CONTROL, PUBLISHED["pc_control"]).converged


def test_mare_counterexample_diverges_below_naive_too():
    assert not mare_fixed_point_mat(C_COUNTEREXAMPLE, 0.70).converged
    assert not mare_fixed_point_mat(C_CONTROL, 0.70).converged


# --- Monte Carlo probe: the robust contrast ---------------------------------------

def test_mc_contrast_at_085():
    kw = dict(T=400, ntraj=600, seed=7, checkpoints=(400,))
    cex = mc_probe(C_COUNTEREXAMPLE, 0.85, **kw)
    ctl = mc_probe(C_CONTROL, 0.85, **kw)
    ratio = cex["late_window_mean_trace"] / ctl["late_window_mean_trace"]
    assert ratio > 10.0


def test_mc_both_settled_at_099():
    kw = dict(T=400, ntraj=600, seed=7, checkpoints=(400,))
    for C in (C_COUNTEREXAMPLE, C_CONTROL):
        out = mc_probe(C, 0.99, **kw)
        late = out["late_window_mean_trace"]
        final = out["checkpoints"][400]
        assert np.isfinite(late)
        assert late <= 2.0 * final  # settled, not still exploding
        # and below the MARE bound (Theorem 4 of Sinopoli et al. 2004)
        assert late <= mare_fixed_point_mat(C, 0.99).trace * 1.05


def test_mc_seed_stability_at_099():
    kw = dict(T=400, ntraj=600, checkpoints=(400,))
    a = mc_probe(C_CONTROL, 0.99, seed=1, **kw)
    b = mc_probe(C_CONTROL, 0.99, seed=2, **kw)
    ma, mb = a["late_window_mean_trace"], b["late_window_mean_trace"]
    assert abs(ma - mb) <= 0.10 * max(ma, mb)
