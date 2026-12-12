"""Regression tests: overflow in the section 6.2 closed-form window
(directive fixes, 2026-12-11).

With the defaults (lam = Sig = v = 1) and R2 = 1e-90,
``window_matched_variance`` returned ``(0.0, inf)``: the required
coefficient A_req ~ 4e180 fits in float64, but the unfactored large
root formed ``sqrt(A_req * (A_req + 4 lam))`` and the product
overflowed.  A 60-digit evaluation gives the true edges
(2.5e-181, 4.0e180) -- both perfectly representable.  The fix
evaluates A_req by staged division and tau_plus in the factored form
``(A_req / (2 lam^2)) * ((1 + 2 lam/A_req) + sqrt(1 + 4 lam/A_req))``,
which never squares A_req.
"""

import numpy as np
import pytest

from applications.correlated_noise import window_matched_variance


def test_window_at_1e_minus_90_is_finite_and_correct():
    win = window_matched_variance(1e-90)
    assert win is not None
    tau_minus, tau_plus = win
    assert np.isfinite(tau_minus) and np.isfinite(tau_plus)
    # 60-digit oracle values.
    assert tau_minus == pytest.approx(2.5e-181, rel=1e-9)
    assert tau_plus == pytest.approx(4.0e180, rel=1e-9)
    assert tau_minus * tau_plus == pytest.approx(1.0, rel=1e-12)


def test_window_at_1e_minus_7_still_matches_docstring():
    tau_minus, tau_plus = window_matched_variance(1e-7)
    assert tau_minus == pytest.approx(2.5e-15, rel=1e-5)
    assert tau_plus == pytest.approx(4.0e14, rel=1e-5)


def _unfactored_window(R2, lam, Sig, v):
    """The pre-fix evaluation, for the identity check at values where
    it does not overflow."""
    B = 4.0 * (Sig + lam * v)
    C = 4.0 * Sig * v
    A_req = (C - B * R2) / R2 ** 2
    tau_plus = ((2.0 * lam + A_req)
                + np.sqrt(A_req * (A_req + 4.0 * lam))) / (2.0 * lam ** 2)
    return 1.0 / (lam ** 2 * tau_plus), tau_plus


@pytest.mark.parametrize("R2,lam,Sig,v", [
    (0.40, 1.0, 1.0, 1.0),
    (0.49, 1.0, 1.0, 1.0),
    (0.0075, 1.0, 0.01, 0.05),
    (1e-3, 2.0, 0.5, 3.0),
    (1e-7, 1.0, 1.0, 1.0),
    (1e-30, 1.0, 1.0, 1.0),
])
def test_factored_form_matches_unfactored_at_moderate_values(R2, lam, Sig, v):
    got = window_matched_variance(R2, lam, Sig, v)
    want = _unfactored_window(R2, lam, Sig, v)
    assert got[0] == pytest.approx(want[0], rel=1e-12)
    assert got[1] == pytest.approx(want[1], rel=1e-12)
    # Product of the roots is 1 / lam^2 at every tolerance.
    assert got[0] * got[1] == pytest.approx(1.0 / lam ** 2, rel=1e-12)
