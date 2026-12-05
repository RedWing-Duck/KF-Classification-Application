"""Audit computations for Saho (2016), "Performance analysis and
design of alpha-beta filters", International Journal of Signal
Processing and Analysis 1:001 -- the printed alpha-beta gain
relations, the stability region, the predicted-error variance
index, and the paper's design example.

Public PDF used for this audit:
https://vibgyorpublishers.org/content/ijspa/ijspa-1-001.pdf

The paper studies the alpha-beta (g-h) tracker

    x_s(k)   = x_p(k) + alpha (z(k) - x_p(k))
    v_s(k)   = v_s(k-1) + (beta / T) (z(k) - x_p(k))
    x_p(k+1) = x_s(k) + T v_s(k)

for a constant-velocity target in measurement noise of variance
``B``, and prints two classical gain relations (its Section 2.1):

    Benedict-Bordner:  beta = alpha^2 / (2 - alpha)
    Kalata:            beta = 2 (2 - alpha) - 4 sqrt(1 - alpha)

together with the stability constraint of its design region
(Eq. (7)):

    0 < alpha < 1,   0 < beta < 4 - 2 alpha.

The paper also prints the minimum-variance (MV) relation
``alpha = sqrt(beta) - beta / 2``, the steady-state final bias
under constant acceleration, ``e_fin = a_c T^2 / beta`` (Eq. (4)),
the predicted-position error variance ``sigma_p^2`` (Eq. (5),
called the smoothing performance index), and the design objective
``J(alpha, beta) = (sigma_p^2 + e_fin^2) / B`` (Eq. (6)), with
normalised design acceleration ``a_d = a_c T^2 / sqrt(B)``.  The
design procedure minimises ``J`` over the stability region.  In
the paper's simulation section (``B = 1 m^2``, ``T = 1 s``,
constant-acceleration target ``0.3 m/s^2``, 1000 Monte Carlo
runs) it prints: "beta = 0.417 was calculated with a_d = 0.3".

Eq. (5) as printed -- a note on grounding.  In the PDF text layer
available to this audit, Eq. (5)'s formula is fragmented and
cannot be read off character by character.  The formula
implemented here,

    sigma_p^2 / B = (2 alpha^2 + alpha beta + 2 beta)
                    / (alpha (4 - 2 alpha - beta)),

was instead DERIVED from the paper's own printed filter equations
(1)-(3) -- the steady-state covariance of the error system solves
a discrete Lyapunov equation, and ``sigma_p^2`` is the predicted
position component -- and verified to agree with that Lyapunov
solution to machine precision at multiple ``(alpha, beta)``
points (the test suite recomputes the Lyapunov solution
independently).  The reconstruction is then confirmed by the
paper's printed design value: minimising
``J(alpha, beta) = sigma_p^2 / B + a_d^2 / beta^2`` at
``a_d = 0.3`` gives ``beta* = 0.4164``, matching the printed
0.417 to its three decimals within 6e-4, and the minimiser lies
on the paper's MV curve ``alpha = sqrt(beta) - beta / 2`` -- the
consistency the paper itself asserts in its discussion of Fig. 2
("the relationship between alpha and beta calculated with (7) is
the same as for the MV filter").  Both the derivation route and
the two confirmations are stated in the audit note; nothing here
rests on reading the fragmented text layer.
"""

import numpy as np
from scipy.optimize import minimize

# Published values (Saho 2016).
PUBLISHED = {
    # Simulation section: B = 1 m^2, T = 1 s, target acceleration
    # 0.3 m/s^2, 1000 Monte Carlo runs.
    "B": 1.0,
    "T": 1.0,
    "a_c": 0.3,
    "a_d": 0.3,
    "beta_design_printed": 0.417,
    "mc_runs": 1000,
}


# --- The printed gain relations ------------------------------------------------

def benedict_bordner_beta(alpha):
    """Benedict-Bordner relation: ``beta = alpha^2 / (2 - alpha)``."""
    return alpha * alpha / (2.0 - alpha)


def kalata_beta(alpha):
    """Kalata relation: ``beta = 2 (2 - alpha) - 4 sqrt(1 - alpha)``.

    This is the shared implementation: the ControlSystems.jl audit
    imports it from here rather than duplicating it.
    """
    return 2.0 * (2.0 - alpha) - 4.0 * np.sqrt(1.0 - alpha)


def mv_alpha(beta):
    """Minimum-variance relation: ``alpha = sqrt(beta) - beta / 2``."""
    return np.sqrt(beta) - beta / 2.0


def in_stability_region(alpha, beta):
    """The design region of Eq. (7): ``0 < alpha < 1`` and
    ``0 < beta < 4 - 2 alpha`` (strict inequalities, as printed)."""
    return 0.0 < alpha < 1.0 and 0.0 < beta < 4.0 - 2.0 * alpha


# --- Variance index, bias, and the design objective -----------------------------

def sigma_p2_over_B(alpha, beta):
    """Predicted-position error variance, normalised:
    ``sigma_p^2 / B = (2 a^2 + a b + 2 b) / (a (4 - 2 a - b))``.

    Derived from the paper's Eqs. (1)-(3) via the discrete
    Lyapunov equation for the error system and verified against
    that solution numerically; see the module docstring.
    """
    return (2.0 * alpha * alpha + alpha * beta + 2.0 * beta) / (
        alpha * (4.0 - 2.0 * alpha - beta))


def final_bias_over_sqrtB(beta, a_d):
    """Steady-state final bias, normalised:
    ``e_fin / sqrt(B) = a_d / beta`` (from Eq. (4),
    ``e_fin = a_c T^2 / beta``, and ``a_d = a_c T^2 / sqrt(B)``)."""
    return a_d / beta


def performance_index(alpha, beta, a_d):
    """The design objective of Eq. (6):
    ``J(alpha, beta) = (sigma_p^2 + e_fin^2) / B
                     = sigma_p^2 / B + a_d^2 / beta^2``."""
    return sigma_p2_over_B(alpha, beta) + a_d * a_d / (beta * beta)


def optimal_gains(a_d):
    """Minimise ``J(alpha, beta)`` over the stability region.

    Deterministic multi-start Nelder-Mead (fixed start grid, fixed
    method, no randomness).  Returns ``(alpha, beta, J)``.
    """
    def objective(u):
        # Penalised outside the design region, so the search never
        # evaluates J where it is meaningless (or singular).
        if not in_stability_region(u[0], u[1]):
            return 1e6 + float(u[0] * u[0] + u[1] * u[1])
        return performance_index(u[0], u[1], a_d)

    best = None
    for a0 in (0.2, 0.437, 0.7):
        for b0 in (0.1, 0.3, 0.6):
            if not in_stability_region(a0, b0):
                continue
            res = minimize(objective,
                           x0=np.array([a0, b0]), method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-12,
                                    "maxiter": 10000})
            a, b = float(res.x[0]), float(res.x[1])
            if in_stability_region(a, b):
                val = performance_index(a, b, a_d)
                if best is None or val < best[2]:
                    best = (a, b, val)
    return best
