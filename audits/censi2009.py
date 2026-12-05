"""Audit computations for Censi (2009), "Geometric Remarks on
Kalman Filtering with Intermittent Observations", arXiv:0906.1637
-- Proposition 1, the scalar case.

Public text used for this audit:
https://ar5iv.labs.arxiv.org/html/0906.1637

Proposition 1 of the paper: for scalar LGB (linear / Gaussian /
Bernoulli) filtering with ``A = a > 1``, information
``I = C' C / R > 0`` and process-noise variance ``Q >= 0``, the
two error functionals have DIFFERENT critical arrival
probabilities ``gamma_bar`` (the paper's notation for the mean
arrival probability):

    E[e^2]  bounded  iff  gamma_bar > gamma_c  = 1 - 1/a^2
    E|e|    bounded  iff  gamma_bar > gamma_c' = 1 - 1/|a|

Hence on the interval ``(gamma_c', gamma_c]`` the SAME filter, at
the SAME arrival probability, has bounded mean absolute error and
unbounded mean square error.  Censi prints the formulas only -- no
numeric instance is substituted in Proposition 1.  The numeric
instance used in this audit, ``a = 2`` (so ``gamma_c = 0.75`` and
``gamma_c' = 0.50``), is arithmetic on the printed formulas, and
is labelled as such wherever it appears.

Two verifications are implemented:

(a) The MSE side, deterministically.  The modified algebraic
    Riccati (MARE) operator of Sinopoli et al. (2004) -- see
    ``audits/sinopoli2004.py``, whose module is specialised to that
    paper's example -- is implemented here with general scalar
    parameters ``(a, Q, R)`` and ``C = 1``:

        h(x) = a^2 x + Q
        g(x) = h(x) - a^2 x^2 / (x + R)
        g_gamma(x) = (1 - gamma) h(x) + gamma g(x)

    Its fixed point, when one exists, bounds ``lim E[P_t]`` above
    (Sinopoli et al., Theorem 4), and no fixed point can exist at
    or below ``gamma_c``.  At ``a = 2, Q = R = 1``: the iteration
    diverges at ``gamma = 0.6`` and does not converge at
    ``gamma = 0.75 = gamma_c``, and converges at ``gamma = 0.8``.

(b) The mean-absolute side, by Monte Carlo of the actual error.
    The unstable plant state itself grows like ``a^k`` and cannot
    be simulated directly over long horizons, so the simulation
    propagates the estimation ERROR ``e_k`` (whose recursion is
    exact and involves only ``e``, the covariance ``P``, and the
    noises): with ``e^- = a e + w`` the prediction error,

        e <- (1 - K) e^- - K v   if the packet arrives,
        e <- e^-                 if it is dropped,

    with ``K = P^- / (P^- + R)`` and ``P`` following the usual
    intermittent Riccati recursion.  At ``gamma = 0.6`` -- strictly
    between the two critical values -- the late-window time/ensemble
    average of ``|e|`` settles (stable across seeds and horizons),
    while the corresponding average of ``e^2`` is carried by rare
    long drop runs and grows by orders of magnitude between seeds
    and horizons: the Monte Carlo signature of a bounded first
    moment and an unbounded second moment.  The simulation's
    caveats are stated in the audit note; the confirmatory
    evidence for the MSE edge is the deterministic MARE pattern,
    not the simulation.
"""

import numpy as np

from audits.sinopoli2004 import MareResult
from audits.sinopoli2004 import critical_value as _sinopoli_critical_value

# The audit instance: arithmetic on Censi's printed formulas
# (Proposition 1 prints no numeric instance of its own).
A = 2.0          # scalar system coefficient, a > 1
C = 1.0          # scalar observation coefficient
Q = 1.0          # process-noise variance (chosen for the audit)
R = 1.0          # measurement-noise variance (chosen; I = C^2/R = 1 > 0)

PUBLISHED = {
    # Proposition 1 (formulas as printed; no numeric instance in
    # the paper):
    "gamma_c_formula": "1 - 1/a^2",
    "gamma_c_abs_formula": "1 - 1/|a|",
    # The audit instance a = 2 (arithmetic on the formulas):
    "a_instance": 2.0,
    "gamma_c_at_2": 0.75,
    "gamma_c_abs_at_2": 0.50,
}

# Monte Carlo defaults (fixed across the audit and the tests).
MC_SEED = 20241205
MC_NTRAJ = 4000
MC_T = 8000


# --- The two critical values (Proposition 1) ---------------------------------

def gamma_c_mse(a):
    """Critical arrival probability for ``E[e^2]``: ``1 - 1/a^2``.

    This is Proposition 1, item 1.  It is also the Sinopoli et al.
    (2004) scalar critical value, so it is computed by that audit's
    function rather than duplicated.
    """
    return _sinopoli_critical_value(a)


def gamma_c_abs(a):
    """Critical arrival probability for ``E|e|``: ``1 - 1/|a|``.

    Proposition 1, item 2.  For ``a > 1`` this is strictly below
    ``gamma_c_mse(a)``: the mean absolute error tolerates a lower
    arrival probability than the mean square error does.
    """
    if abs(a) <= 1.0:
        raise ValueError("critical value formulas need |a| > 1")
    return 1.0 - 1.0 / abs(a)


# --- Generalised MARE (the Sinopoli operator with general parameters) ---------

def h(x, a=A, q=Q):
    """Covariance after one dropped packet: h(x) = a^2 x + q."""
    return a * a * x + q


def g(x, a=A, q=Q, r=R):
    """Covariance after one received packet (scalar, C = 1):

    g(x) = h(x) - a^2 x^2 / (x + r).
    """
    return h(x, a, q) - a * a * x * x / (x + r)


def mare_step(x, gamma_bar, a=A, q=Q, r=R):
    """One MARE iteration: (1 - gamma) h(x) + gamma g(x)."""
    return (1.0 - gamma_bar) * h(x, a, q) + gamma_bar * g(x, a, q, r)


def mare_fixed_point(gamma_bar, a=A, q=Q, r=R, start=0.0, tol=1e-12,
                     max_iter=200000, cap=1e12):
    """Fixed point of the MARE operator at arrival ``gamma_bar``.

    Same iteration and return convention as
    ``audits.sinopoli2004.mare_fixed_point`` (whose parameters are
    fixed to that paper's example), generalised to ``(a, q, r)``.
    Returns a ``MareResult``: ``converged`` with the fixed point,
    ``exceeded_cap`` on geometric divergence, or neither if the
    iteration is still creeping at ``max_iter`` -- the behaviour at
    the critical value.
    """
    if not (0.0 < gamma_bar < 1.0):
        raise ValueError("gamma_bar must be in (0, 1)")
    x = float(start)
    for n in range(1, max_iter + 1):
        y = mare_step(x, gamma_bar, a, q, r)
        if y > cap:
            return MareResult(value=y, converged=False,
                              exceeded_cap=True, iterations=n,
                              start=float(start), cap=cap,
                              residual=None)
        if abs(y - x) <= tol * max(1.0, abs(y)):
            return MareResult(value=y, converged=True,
                              exceeded_cap=False, iterations=n,
                              start=float(start), cap=cap,
                              residual=abs(mare_step(y, gamma_bar,
                                                     a, q, r) - y))
        x = y
    return MareResult(value=x, converged=False, exceeded_cap=False,
                      iterations=max_iter, start=float(start), cap=cap,
                      residual=None)


# --- Monte Carlo of the actual error ------------------------------------------

def mc_error_run(gamma_bar, T=MC_T, ntraj=MC_NTRAJ, seed=MC_SEED,
                 a=A, q=Q, r=R):
    """Simulate the intermittent-KF error at arrival ``gamma_bar``.

    Propagates ``ntraj`` independent error trajectories (vectorised)
    together with their covariances, as described in the module
    docstring: the plant state is never formed, so nothing overflows
    even though ``a > 1``.  ``e_0 ~ N(0, 1)``, ``P_0 = 1``.

    Returns a dict with the ensemble/time averages of ``|e|`` and
    ``e^2`` over the second half of the horizon (``late``) and over
    its last quarter (``last_quarter``), and the ensemble mean of
    ``P`` at the final step.  Interpretation: where the true moment
    is finite, the averages settle and agree across seeds; where it
    is infinite (``e^2`` at ``gamma_bar <= gamma_c``), the averages
    are dominated by the rarest long drop runs in the ensemble and
    jump by orders of magnitude between seeds and horizons.  That
    instability is reported, not smoothed over.
    """
    if not (0.0 < gamma_bar < 1.0):
        raise ValueError("gamma_bar must be in (0, 1)")
    rng = np.random.default_rng(seed)
    P = np.ones(ntraj)
    e = rng.standard_normal(ntraj)
    abs_late = sq_late = abs_q = sq_q = 0.0
    n_late = n_q = 0
    for k in range(1, T + 1):
        w = rng.standard_normal(ntraj) * np.sqrt(q)
        e_pred = a * e + w
        P_pred = a * a * P + q
        arrived = rng.random(ntraj) < gamma_bar
        v = rng.standard_normal(ntraj) * np.sqrt(r)
        K = P_pred / (P_pred + r)
        e = np.where(arrived, (1.0 - K) * e_pred - K * v, e_pred)
        P = np.where(arrived, (1.0 - K) * P_pred, P_pred)
        if k > T // 2:
            abs_late += float(np.mean(np.abs(e)))
            sq_late += float(np.mean(e * e))
            n_late += 1
        if k > 3 * T // 4:
            abs_q += float(np.mean(np.abs(e)))
            sq_q += float(np.mean(e * e))
            n_q += 1
    return {"gamma_bar": gamma_bar, "T": T, "ntraj": ntraj,
            "seed": seed,
            "mean_abs_late": abs_late / n_late,
            "mean_sq_late": sq_late / n_late,
            "mean_abs_last_quarter": abs_q / n_q,
            "mean_sq_last_quarter": sq_q / n_q,
            "mean_P_end": float(np.mean(P))}
