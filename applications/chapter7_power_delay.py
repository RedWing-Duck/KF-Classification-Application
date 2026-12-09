"""Chapter 7 applications of the failure-set classification.

Thesis sections 7.3 and 7.4 (Holder 2026): two regimes in which the
*optimal* filter itself produces a bounded failure window, beyond the
matched-variance window of section 6.2.  Until now the repo only
quoted these results in prose (the section 6 note called 6.2 "the one
place" the optimal filter windows, which the thesis-alignment audit
of 2026-12-09 flagged as an overstatement); this module implements
both families so their failure sets can be classified with
``kfclass.core.analyse`` / ``classify``.

Section 7.3 -- the power family (Theorems 7.8 and 7.9).  A
one-parameter family of coloured measurement noises with spectrum

    S_{beta,tau}(omega) = K tau^beta / (1 + tau^2 omega^2),
    Var eta = v(tau) = K tau^(beta-1) / 2,     tau in (0, inf), K > 0.

beta = 0 is matched zero-frequency power (K = 1/Pi, section 6.1) and
beta = 1 is matched variance (K = 2v, section 6.2).  The optimal
error is the root of Proposition 6.10 with v = v(tau):

    A(tau) P^2 + B P - C = 0,
    A(tau) = (1 - lam*tau)^2 / tau,  B = 4 (Sig + lam v),  C = 4 Sig v,
    P = 2C / (B + sqrt(B^2 + 4 A C)).

Theorem 7.8: the sweep is causally ordered iff beta lies outside
(0, 2); for 0 < beta < 2, P -> 0 at both ends with P > 0, so every
0 < R2 < max P gives a bounded window, and by Theorem 7.9 (every
critical point is a strict local maximum) it is exactly one window.
Boundary limits (Theorem 7.8 and its following paragraph): for
beta < 0, P -> F as tau -> 0; for beta = 0, P -> sigma_*^2(1/K) as
tau -> 0; for beta = 2, P -> sigma_*^2(lam^2/K) as tau -> inf (not
F); for beta > 2, P -> F as tau -> inf.

Section 7.4 -- sensor delay (Proposition 7.11, Counterexample 7.12).
The observation is the delayed signal plus white noise,
y_d(t) = s(t - d) + eta(t), eta of intensity 1/Pi.  Every delay gives
an experiment with the same law up to a time shift, yet the optimal
filtering error is

    P(d) = F - exp(-2 lam d) (F - sigma_*^2(Pi)),

strictly increasing in d.  Along the non-monotone latency sweep
d(theta) = theta e^{-theta} the delay rises on (0, 1) and falls on
(1, inf), so the optimal filter windows in theta for every
sigma_*^2 < R2 < P(1/e): the classes along theta are All
(R2 <= sigma_*^2), window (sigma_*^2 < R2 < P(1/e)) and Empty
(R2 >= P(1/e)), with both endpoint limits equal to sigma_*^2.

Worked values used as test oracles:
  7.4, lam = 1, Sig = 0.01, Pi = 1 (printed in the thesis):
      P(0) = 0.0099505, P(1/e) = 0.0099763.
  7.3 at beta = 1, i.e. section 6.2 with lam = 1, Sig = 0.01,
      v = 0.05 (so K = 2v = 0.1; the thesis's section 6.2 /
      Figure B.7 example): Pmax = 0.008333 at tau = 1, and at
      R2 = 0.8 * Pmax the window is (0.091673, 10.908327).
"""

import numpy as np

from kfclass.core import g_star, sigma2


def sigma_star2(Pi, lam=1.0, Sig=0.01):
    """Optimal steady-state error at precision ``Pi`` (thesis sigma_*^2).

    Evaluated through ``kfclass.core`` so the value is the repo's own
    ``sigma2(g_star(Pi), Pi)``, not a re-derived formula.
    """
    return float(sigma2(g_star(Pi, lam, Sig), Pi, lam, Sig))


def p_power_family(tau, beta, K=1.0, lam=1.0, Sig=0.01):
    """Optimal error of the section 7.3 power family at correlation time tau.

    The root of Proposition 6.10 with v = v(tau) = (K/2) tau^(beta-1),
    evaluated in the v-scaled variables

        A~/v,  B~/v = 4 (Sig/v + lam),  C~/v = 4 Sig,

    with Sig/v = (2 Sig/K) tau^(1-beta) and A/v = (2/K) (1-lam tau)^2
    tau^(-beta) formed directly, so no intermediate overflows on the
    classifier's whole probe range (tau from 1e-250 to 1e250, beta in
    [-1, 3]): where a scaled coefficient overflows to inf the error
    tends to its true limit 0 or F, never to a NaN.  The discriminant
    uses ``np.hypot`` with sqrt(A~) * sqrt(C~), the same device as
    ``applications.correlated_noise.p_matched_power``.
    """
    if K <= 0:
        raise ValueError(f"K must be positive, got {K!r}")
    tau = np.asarray(tau, dtype=float)
    with np.errstate(all="ignore"):
        # A/v formed as ((1 - lam tau) tau^(-beta/2))^2 * (2/K): the
        # separate factors (1 - lam tau)^2 and tau^(-beta) overflow /
        # underflow against each other at the probe extremes
        # (tau = 1e250, beta = 3/2 gives inf * 0 = NaN).
        A_s = (2.0 / K) * ((1.0 - lam * tau) * tau ** (-0.5 * beta)) ** 2
        B_s = 4.0 * ((2.0 * Sig / K) * tau ** (1.0 - beta) + lam)
        C_s = 4.0 * Sig
        root = np.hypot(B_s, 2.0 * np.sqrt(A_s) * np.sqrt(C_s))
        return 2.0 * C_s / (B_s + root)


def power_sweep(beta, K=1.0, lam=1.0, Sig=0.01):
    """``(f, df)`` pair for the power family, in the kfclass sweep style.

    ``f(tau)`` is :func:`p_power_family`.  ``df`` is the implicit
    derivative of Phi(tau, P) = A P^2 + B P - C = 0,

        P' = -Phi_tau / Phi_P,
        Phi_tau = A' P^2 - 4 v' (Sig - lam P)   (thesis, Thm 7.9 proof),
        Phi_P   = 2 A P + B,

    with A' = (lam^2 tau^2 - 1) / tau^2 and v'/v = (beta - 1) / tau.
    Phi_tau is evaluated in the tau-scaled form
    ``tau * Phi_tau = (lam^2 tau - 1/tau) P^2 - 4 (beta-1) v (Sig - lam P)``:
    as tau -> 0 the two terms of Phi_tau are both O(tau^(beta-2)) and
    cancel to O(tau^(beta-1)) with a relative residue of order beta,
    while in the scaled form their leading parts *add* to
    -2 Sig K beta tau^(beta-1), so the sign of the derivative stays
    reliable for beta away from 0.  At beta = 0 exactly the leading
    terms cancel identically (the family degenerates to the
    section 6.1 sweep); classify that boundary through
    ``applications.correlated_noise`` instead, where it belongs.

    Grid note for the ordered regimes (beta outside (0, 2)): there
    the curve saturates to its endpoint limit (F or sigma_*^2) to
    machine precision over whole decades, and derivative samples in
    the saturated tail are rounding noise, which the scan can read
    as spurious turning points at the limit value.  Analyse those
    betas on a grid that stops where the curve is still resolved
    (e.g. ``grid_lo=-12`` for beta = -1/2, ``grid_hi=8`` for
    beta = 2); the endpoint limits come from ``f`` probes and are
    unaffected.  Inside the windowed band 0 < beta < 2 the default
    grid is clean (no unresolved cells in the tested cases).
    """
    if K <= 0:
        raise ValueError(f"K must be positive, got {K!r}")

    def f(tau):
        return p_power_family(tau, beta, K, lam, Sig)

    def df(tau):
        scalar = np.ndim(tau) == 0
        tau = np.asarray(tau, dtype=float)
        with np.errstate(all="ignore"):
            P = p_power_family(tau, beta, K, lam, Sig)
            v = 0.5 * K * tau ** (beta - 1.0)
            A = (1.0 - lam * tau) ** 2 / tau
            B = 4.0 * (Sig + lam * v)
            tau_phi_tau = ((lam ** 2 * tau - 1.0 / tau) * P ** 2
                           - 4.0 * (beta - 1.0) * v * (Sig - lam * P))
            out = -tau_phi_tau / (tau * (2.0 * A * P + B))
        return float(out) if scalar else out

    return f, df


def p_delay(d, lam=1.0, Sig=0.01, Pi=1.0):
    """Optimal filtering error at sensor delay d (Proposition 7.11).

    P(d) = F - exp(-2 lam d) (F - sigma_*^2(Pi)), with F = Sig / lam.
    """
    F = Sig / lam
    return F - np.exp(-2.0 * lam * np.asarray(d, dtype=float)) * (F - sigma_star2(Pi, lam, Sig))


def delay_of_theta(theta):
    """The latency profile d(theta) = theta e^{-theta} of section 7.4."""
    theta = np.asarray(theta, dtype=float)
    with np.errstate(all="ignore"):
        return theta * np.exp(-theta)


def p_delay_sweep(theta, lam=1.0, Sig=0.01, Pi=1.0):
    """Optimal error along the latency sweep theta -> P(d(theta))."""
    return p_delay(delay_of_theta(theta), lam, Sig, Pi)


def delay_sweep(lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for the section 7.4 latency sweep.

    ``f(theta) = P(theta e^{-theta})`` and, with
    d'(theta) = e^{-theta} (1 - theta),

        f'(theta) = 2 lam (F - sigma_*^2) e^{-2 lam d} e^{-theta} (1 - theta),

    which is positive on (0, 1) and negative on (1, inf): the single
    turning point is the maximum at theta = 1, where d = 1/e.  For
    theta beyond ~745, e^{-theta} underflows and f is identically
    sigma_*^2 with df = 0; the classifier reads those pieces as
    directionless, which is honest -- the curve is flat there to
    machine precision, at its endpoint limit.
    """
    F = Sig / lam
    gap = F - sigma_star2(Pi, lam, Sig)

    def f(theta):
        return p_delay_sweep(theta, lam, Sig, Pi)

    def df(theta):
        scalar = np.ndim(theta) == 0
        theta = np.asarray(theta, dtype=float)
        with np.errstate(all="ignore"):
            out = (2.0 * lam * gap * np.exp(-2.0 * lam * delay_of_theta(theta))
                   * np.exp(-theta) * (1.0 - theta))
        return float(out) if scalar else out

    return f, df
