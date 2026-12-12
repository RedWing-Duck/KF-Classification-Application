"""Correlated-noise applications of the failure-set classification.

Thesis section 6 (Holder 2026): give the measurement noise a correlation
time tau and sweep tau, under two different normalisations of the same
noise. The normalisation is a modelling choice, and it changes the
topology of the failure set.

Section 6.2 -- matched variance (Proposition 6.10 / Counterexample 6.11).
The noise variance v is held fixed as tau grows. The optimal stationary
error P is the positive root of

    A(tau) P^2 + B P - C = 0,
    A(tau) = (1 - lam*tau)^2 / tau,  B = 4 (Sig + lam v),  C = 4 Sig v,

computed in the stable form P = 2C / (B + sqrt(B^2 + 4 A C)).
A vanishes at tau = 1/lam, so P humps: it peaks at tau = 1/lam with
Pmax = Sig v / (Sig + lam v). Any tolerance R2 below the peak cuts the
hump twice, at tau_- and tau_+, with tau_- * tau_+ = 1/lam^2 -- a bounded
failure window produced by the *optimal* filter.

Section 6.1 -- matched zero-frequency power (Proposition 6.4 /
Theorem 6.6). Precision Pi enters: the noise is normalised so its
zero-frequency power stays 1/Pi. In the dimensionless coordinates
nu = 2 Sig Pi / lam^2, t = lam tau, with floor F = Sig / lam,

    P/F = 2 / (1 + nu t + sqrt((1 + nu t)^2 + nu (1 - t)^2)).

P is strictly decreasing in tau (Theorem 6.6), so at any tolerance the
failure set is a single lower ray: failure only near the white-noise
limit, then safe for good. No window is possible.

Worked values used as the test oracle:
  6.2, lam = Sig = v = 1, R2 = 0.40: Pmax = 0.50 at tau = 1,
      window (tau_-, tau_+) ~= (0.146, 6.85), tau_- * tau_+ = 1.
      (These are the Stage 6 / Task 10 verification record's values
      for Proposition 6.10, not values printed in the thesis: the
      thesis's own section 6.2 / Figure B.7 worked example uses
      lam = 1, Sig = 0.01, v = 0.05, with Pmax = 0.008333.)
  6.1, lam = 1, Sig = 0.01, Pi = 1: P(1) = 0.0098039, P(10) = 0.0067813;
      at R2 = 0.0075 the failure set is the lower ray (0, tau*_R).
"""

import numpy as np


def p_matched_variance(tau, lam=1.0, Sig=1.0, v=1.0):
    """Optimal stationary error at matched variance (thesis 6.2)."""
    tau = np.asarray(tau, dtype=float)
    A = (1.0 - lam * tau) ** 2 / tau
    B = 4.0 * (Sig + lam * v)
    C = 4.0 * Sig * v
    return 2.0 * C / (B + np.sqrt(B ** 2 + 4.0 * A * C))


def p_matched_power(tau, lam=1.0, Sig=0.01, Pi=1.0):
    """Optimal stationary error at matched zero-frequency power (6.1)."""
    tau = np.asarray(tau, dtype=float)
    # Factored as (Sig/lam) * (Pi/lam): the direct 2*Sig*Pi/lam**2
    # raises OverflowError at lam = 1e200 even when nu itself is
    # order 1 (thesis-alignment audit 2026-12-09, section 3).
    nu = 2.0 * (Sig / lam) * (Pi / lam)
    t = lam * tau
    F = Sig / lam
    # Overflow-safe root (finding 4 of the 2026-12-09 review): the
    # textbook form sqrt((1 + nu t)^2 + nu (1 - t)^2) overflows float64
    # for t ~ 1e160, because (1 + nu t)^2 -> inf (RuntimeWarning, and
    # the value collapses).  np.hypot computes the same root,
    # sqrt(a^2 + b^2) with a = 1 + nu t and b = sqrt(nu) (1 - t),
    # without ever squaring into overflow; values at moderate tau are
    # unchanged (checked to 1e-12 relative against the direct form).
    a = 1.0 + nu * t
    root = np.hypot(a, np.sqrt(nu) * (1.0 - t))
    return F * 2.0 / (a + root)


def window_matched_variance(R2, lam=1.0, Sig=1.0, v=1.0):
    """Failure window (tau_-, tau_+) at tolerance R2, or None.

    A window exists iff R2 is below the peak Pmax = Sig v / (Sig + lam v)
    (and above the endpoint limits, which are 0 at both ends here).

    The edges are computed in closed form, not by a bracketed search:
    setting P = R2 in the quadratic gives the required coefficient
    A_req = (C - B R2) / R2^2, and (1 - lam tau)^2 / tau = A_req is a
    quadratic in tau, lam^2 tau^2 - (2 lam + A_req) tau + 1 = 0. The
    large root is a sum (no cancellation); the small root follows from
    the product of the roots, tau_- * tau_+ = 1 / lam^2. A bracketed
    search over any fixed tau range misses extreme tolerances -- at
    R2 = 1e-7 the edges sit near 2.5e-15 and 4.0e14.

    The closed form is evaluated in a scaled form that never squares
    A_req (directive fixes, 2026-12-11): A_req is formed by staged
    division, ((C - B R2) / R2) / R2, and the large root as

        tau_+ = (A_req / (2 lam^2)) * ((1 + 2 lam / A_req)
                                       + sqrt(1 + 4 lam / A_req)),

    which is algebraically identical to ((2 lam + A_req)
    + sqrt(A_req (A_req + 4 lam))) / (2 lam^2) -- factor A_req out of
    the root -- but at R2 = 1e-90, where A_req ~ 4e180 still fits in
    float64 while the product A_req * (A_req + 4 lam) overflows, the
    unfactored form returned (0, inf); the scaled form returns the
    correct edges (2.5e-181, 4.0e180).

    Raises ``ValueError`` for ``R2 <= 0``: the thesis's hypothesis
    H1 requires a positive tolerance.  (Before 2026-12-09 this
    returned a bogus window at R2 = -1 and raised ZeroDivisionError
    at R2 = 0; thesis-alignment audit, section 3.)
    """
    if R2 <= 0:
        raise ValueError(f"tolerance R2 must be positive, got {R2!r}")
    pmax = Sig * v / (Sig + lam * v)
    if R2 >= pmax:
        return None
    B = 4.0 * (Sig + lam * v)
    C = 4.0 * Sig * v
    # Scaled evaluation (directive fixes, 2026-12-11): staged division
    # for A_req, and tau_plus factored so A_req is never squared --
    # see the docstring. tau_minus still follows from the product of
    # the roots, tau_- * tau_+ = 1 / lam^2.
    A_req = ((C - B * R2) / R2) / R2
    tau_plus = (A_req / (2.0 * lam ** 2)) * (
        (1.0 + 2.0 * lam / A_req) + np.sqrt(1.0 + 4.0 * lam / A_req))
    tau_minus = 1.0 / (lam ** 2 * tau_plus)
    return float(tau_minus), float(tau_plus)


def lower_ray_edge_matched_power(R2, lam=1.0, Sig=0.01, Pi=1.0):
    """Crossing tau*_R of the 6.1 curve with tolerance R2, or None.

    P decreases from its tau -> 0 limit; the failure set is the lower
    ray (0, tau*_R) when R2 sits below that limit, and empty when R2
    is at or above it.

    The start value is the analytic limit P(0+) = F * 2 / (1 +
    sqrt(1 + nu)), not a probe at a fixed tau.  The previous version
    probed P(1e-12) as a proxy for P(0+); at large lam the probe point
    sits at dimensionless t = lam * 1e-12, already far along the
    decayed curve, so it returned None for tolerances the curve does
    cross near tau = 0 (finding 4, sub-claim (ii) of the 2026-12-09
    review, verified with exact parameters in DarkSnail's HEAD
    re-run: at lam = 1e12, Sig = 1e10, Pi = 1e12 the true P(0+) is
    9.950494e-3 but P(1e-12) is already 9.803922e-3, below
    R2 = 0.0099).

    The crossing itself is the exact closed form of thesis
    Proposition 6.7, in the factored normal-form variables
    ``r = R2 / F`` and ``r_star = 2 / (1 + sqrt(1 + nu))``
    (= P(0+) / F):

        tau*_R = (r_star - r) * (nu*r + 2*(1 + sqrt(1 + nu)))
                 / (lam * nu * r * ((2 - r)
                    + 2*sqrt((1 - r) * (1 + 1/nu)))).

    This replaces the bracketed log-space brentq solve used until
    2026-12-09: the factored form has no bracket to miss, no
    cancellation, and no overflow — at lam = 1e200 the brentq path
    raised OverflowError in the ``lam ** 2`` of ``nu`` while the
    closed form returns 1.7199009876724153e-199 for the standard
    witness (thesis-alignment audit 2026-12-09, section 3.1, where
    the form is verified against a 60-digit oracle).  ``nu`` is
    factored as ``2 * (Sig/lam) * (Pi/lam)`` for the same reason.

    Raises ``ValueError`` for ``R2 <= 0`` (thesis hypothesis H1);
    returns None when ``R2 >= P(0+)``.
    """
    if R2 <= 0:
        raise ValueError(f"tolerance R2 must be positive, got {R2!r}")
    F = Sig / lam
    nu = 2.0 * (Sig / lam) * (Pi / lam)
    p_start = F * 2.0 / (1.0 + np.sqrt(1.0 + nu))
    if R2 >= p_start:
        return None
    r = R2 / F
    r_star = 2.0 / (1.0 + np.sqrt(1.0 + nu))
    num = (r_star - r) * (nu * r + 2.0 * (1.0 + np.sqrt(1.0 + nu)))
    den = lam * nu * r * ((2.0 - r)
                          + 2.0 * np.sqrt((1.0 - r) * (1.0 + 1.0 / nu)))
    return float(num / den)
