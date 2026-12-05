"""Tests for the Censi (2009) Proposition 1 audit.

Anchors: the two printed critical-value formulas
``gamma_c = 1 - 1/a^2`` (for ``E[e^2]``) and
``gamma_c' = 1 - 1/|a|`` (for ``E|e|``); the instance ``a = 2``
(arithmetic on the formulas; the paper prints no numeric
instance); the MARE divergence / non-convergence / convergence
pattern at ``gamma = 0.6 / 0.75 / 0.8``; and the Monte Carlo of the
actual error at ``gamma = 0.6``, where ``E|e|`` settles across
seeds while the ``E[e^2]`` sample average does not.
"""

import numpy as np
import pytest

from audits.censi2009 import (
    PUBLISHED, gamma_c_abs, gamma_c_mse, mare_fixed_point, mc_error_run,
)
from audits.sinopoli2004 import critical_value


def test_critical_value_formulas():
    assert gamma_c_mse(2.0) == pytest.approx(
        PUBLISHED["gamma_c_at_2"], abs=1e-12)
    assert gamma_c_abs(2.0) == pytest.approx(
        PUBLISHED["gamma_c_abs_at_2"], abs=1e-12)
    # The MSE critical value is the Sinopoli et al. (2004) formula,
    # computed by that audit's function (not duplicated).
    for a in (1.25, 1.5, 2.0, 3.0):
        assert gamma_c_mse(a) == critical_value(a)
    # The absolute-error critical value is strictly below the MSE
    # one for every a > 1: the split interval is nonempty.
    for a in (1.1, 1.5, 2.0, 3.0, 10.0):
        assert 0.0 < gamma_c_abs(a) < gamma_c_mse(a) < 1.0


def test_mare_pattern_at_a2():
    # Below gamma_c: geometric divergence.
    assert mare_fixed_point(0.6).exceeded_cap
    # At gamma_c itself: no fixed point (iteration still creeping).
    r = mare_fixed_point(0.75, max_iter=50000)
    assert not r.converged and not r.exceeded_cap
    assert r.value > 1e3  # it is growing, not settling
    # Above gamma_c: a genuine fixed point.
    r = mare_fixed_point(0.8)
    assert r.converged
    assert r.residual < 1e-8


def test_mc_split_at_gamma_0p6():
    # Reduced-size version of the run script's Monte Carlo (same
    # seeds): gamma = 0.6 is strictly between gamma_c' = 0.50 and
    # gamma_c = 0.75.
    kw = dict(T=4000, ntraj=2000)
    r1 = mc_error_run(0.6, seed=20241205, **kw)
    r2 = mc_error_run(0.6, seed=7, **kw)
    # E|e| settles: both seeds land in a common band and agree.
    for r in (r1, r2):
        assert 1.8 < r["mean_abs_late"] < 3.5
    assert abs(r1["mean_abs_late"] - r2["mean_abs_late"]) <= \
        0.20 * max(r1["mean_abs_late"], r2["mean_abs_late"])
    # E[e^2] does not settle: sample values are huge compared with
    # the settled control and far above the E|e| scale.
    ctrl = mc_error_run(0.9, seed=20241205, **kw)
    for r in (r1, r2):
        assert r["mean_sq_late"] > 50.0 * ctrl["mean_sq_late"]
    # The covariance ensemble mean is likewise carried by the tail.
    assert r1["mean_P_end"] > 20.0 * ctrl["mean_P_end"]
