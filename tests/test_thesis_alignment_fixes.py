"""Regression tests for the thesis-alignment fix package (2026-12-09).

Witnesses are the exact ones from DarkSnail's thesis-alignment audit
(``audits/THESIS-ALIGNMENT-FIXES-2026-12-09.md``):

- the kappa = 2 window-onset boundary of thesis Proposition 5.8,
  ``precision_sweep(50.0, 1.0, 1.0, 0.01)``, where the unfactored
  chain-rule derivative cancelled catastrophically (hundreds of
  spurious turning points in the float scan — and an outright
  brentq failure on some builds — and a stalled, uncertified
  interval scan);
- the Hill sweep at Pi = 1e160, whose ``Pi**2`` overflowed;
- the correlated-noise defects: bogus window / ZeroDivisionError /
  brentq sign error at R2 <= 0, OverflowError at lam = 1e200, and
  the Proposition 6.7 closed form that replaces the root-finder.
"""

import time

import numpy as np
import pytest

from kfclass.core import analyse, classify, hill_sweep, name, precision_sweep
from kfclass.interval import analyse_certified
from applications.correlated_noise import (
    lower_ray_edge_matched_power,
    p_matched_power,
    window_matched_variance,
)


# ------------------------------------------------------------- kappa = 2
def test_kappa2_precision_analysis_is_clean():
    # Proposition 5.8 at kappa = c/(F*Pi0) = 2: sigma2(Pi) is
    # strictly decreasing from F (approached from below) to H
    # (approached from above), with no turning points.
    A = analyse(*precision_sweep(50.0, 1.0, 1.0, 0.01))
    assert A["turns"] == []
    assert A["approach_minus"] == "below"
    assert A["approach_plus"] == "above"
    assert A["unresolved"] == []


def test_kappa2_precision_classes():
    A = analyse(*precision_sweep(50.0, 1.0, 1.0, 0.01))
    # R2 = F = 0.01: approached strictly from below, so Empty.
    assert name(classify(A, 0.01)["class"]) == "Empty"
    # R2 = H = 0.005: approached strictly from above, so All.
    assert name(classify(A, 0.005)["class"]) == "All"
    # Between H and F: a single lower ray whose edge is the
    # analytic crossing log10(p) = log10((75 + 25*sqrt(17))/2).
    out = classify(A, 0.0075)
    assert name(out["class"]) == "lower ray"
    assert len(out["components"]) == 1
    lo, hi = out["components"][0]
    assert lo == -250.0
    assert hi == pytest.approx(1.949579397375479, abs=1e-9)


def test_kappa2_precision_certified():
    t0 = time.time()
    R = analyse_certified("precision", Pi0=50.0)
    elapsed = time.time() - t0
    assert R["fully_certified"] is True
    assert R["turns"] == []
    assert R["unresolved"] == []
    # The audit's factored-form run took ~0.3 s; the pre-fix scan
    # stalled past 60 s.  A generous bound that still catches a
    # regression to the stall.
    assert elapsed < 20.0


def test_precision_factored_derivative_matches_chain_rule():
    # Away from the cancellation regime the factored derivative of
    # Proposition 5.8 / Lemma 3.7 is the chain rule, algebraically;
    # check it against a centred finite difference of f itself.
    f, df = precision_sweep(20.0, 1.0, 1.0, 0.01)
    for p in (1e-3, 0.37, 1.0, 7.5, 50.0, 1e3):
        h = p * 1e-6
        fd = (float(f(p + h)) - float(f(p - h))) / (2 * h)
        assert float(df(p)) == pytest.approx(fd, rel=1e-5)


# ------------------------------------------------------------- Hill 1e160
def test_hill_pi1e160_analyse_no_overflow():
    A = analyse(*hill_sweep(1e160))
    assert A["turns"] == []
    # The curve rises from sigma2(G = c) = 0.005 toward F = 0.01
    # (crossing near theta ~ Pi), so at R2 = 0.0075 the failure set
    # is the upper ray — the classes DarkSnail's Rust bridge reports
    # at Pi = 1e160.
    assert name(classify(A, 0.0075)["class"]) == "upper ray"
    assert name(classify(A, 0.004)["class"]) == "All"
    assert name(classify(A, 0.02)["class"]) == "Empty"


def test_hill_pi1e160_certified_no_exception():
    # Either certifies or reports unresolved honestly; it must not
    # raise (the Pi**2 OverflowError of the pre-fix code).
    R = analyse_certified("hill", Pi=1e160)
    assert "fully_certified" in R
    assert isinstance(R["unresolved"], list)


# ------------------------------------------------------- correlated noise
def test_window_matched_variance_rejects_nonpositive_R2():
    with pytest.raises(ValueError):
        window_matched_variance(-1.0)   # was: bogus (0.0718, 13.928)
    with pytest.raises(ValueError):
        window_matched_variance(0.0)    # was: ZeroDivisionError


def test_lower_ray_edge_rejects_nonpositive_R2():
    with pytest.raises(ValueError):
        lower_ray_edge_matched_power(-1.0)  # was: brentq sign error
    with pytest.raises(ValueError):
        lower_ray_edge_matched_power(0.0)   # was: returned inf


def test_lower_ray_edge_prop67_values_unchanged():
    # The values the brentq solve produced (and DarkSnail's 60-digit
    # oracle confirms), now from the Proposition 6.7 closed form.
    assert lower_ray_edge_matched_power(0.001) == pytest.approx(
        116.4990774876346, rel=1e-12)
    assert lower_ray_edge_matched_power(0.0075) == pytest.approx(
        7.8552379047238, rel=1e-12)
    assert lower_ray_edge_matched_power(
        0.0099, 1e12, 1e10, 1e12) == pytest.approx(
        4.225107936450e-13, rel=1e-12)
    assert lower_ray_edge_matched_power(
        0.005, 1e14, 1e12, 1e14) == pytest.approx(
        1.719900987672e-13, rel=1e-12)


def test_lower_ray_edge_lam1e200_no_overflow():
    # The brentq path raised OverflowError here (lam**2 in nu).
    edge = lower_ray_edge_matched_power(0.005, 1e200, 1e198, 1e200)
    assert edge == pytest.approx(1.7199009876724153e-199, rel=1e-12)
    # And p_matched_power itself no longer overflows at lam = 1e200.
    val = float(p_matched_power(1.0, 1e200, 1e198, 1e200))
    assert np.isfinite(val) and val > 0.0


def test_lower_ray_edge_none_at_or_above_start():
    # P(0+) at the defaults is 0.0099504938...; at/above it, no ray.
    assert lower_ray_edge_matched_power(0.00995) is not None
    assert lower_ray_edge_matched_power(0.00996) is None
    assert lower_ray_edge_matched_power(0.02) is None
